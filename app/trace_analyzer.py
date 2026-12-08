"""Chrome Trace 流式内存分析器：分块 CTC 跨块存活 CPU 分配核对。

输入是 PyTorch Profiler ``profile(profile_memory=True)`` 导出的**单次运行**
Chrome Trace JSON（``{"traceEvents": [...], ...}`` 或裸 ``[...]``），输出每个
分块标记区间内的 CPU 内存分配，到“下一块开始”时仍存活的笔数与字节数。

设计约束（与任务书逐条对应）
----------------------------
1. **流式 UTF-8**：调用方按任意字节边界喂入数据，内部只缓存至多 3 个不完整
   UTF-8 续字节；多字节字符被切碎时解码结果与整段输入完全一致。
2. **只保留相关事件**：扫描器逐事件产出，内存事件（``name == "[memory]"`` 的
   CPU 事件）与本服务的分块标记（``ctc_chunk_<i>_(recompute|backward)``）之外
   的事件读到即丢弃，解析内存不随无关事件数增长。
3. **有界内存 + 外存归并**：相关事件在内存中最多保留 ``MAX_EVENTS``(=4096)
   条，超出则把当前批次按 ``(ts, seq)`` 排序后写成 JSONL 临时段（run）；
   分析阶段对全部段做 k 路归并，内存占用与事件总数无关。临时文件峰值字节
   会如实统计并在报告中返回。
4. **事件可乱序**：归并键为 ``(ts, seq)``，其中 ``seq`` 是事件在**原文件中的
   序号**（无关事件也计数，保证同刻顺序与原文件一致）。
5. **同址匹配**：正 ``Bytes`` 为分配、负 ``Bytes`` 为释放，按 ``Addr`` 配对；
   同址释放后地址可再次分配；同址同刻按原文件顺序（seq）处理；没有对应分配
   的释放直接略过；同址未释放又分配属于损坏轨迹，抛出 :class:`TraceFormatError`。
6. **标记校验**：无标记、标记交叠、JSON 损坏/截断均只报错（不产出部分报告）。
"""

from __future__ import annotations

import bisect
import heapq
import json
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

# ---------------------------------------------------------------------------
# 常量与错误类型
# ---------------------------------------------------------------------------
MAX_EVENTS = 4096
"""解析阶段内存中最多同时保留的相关事件条数（题目上限）。"""

# CPU 内存事件（torch profiler: Device Type 0 == CPU；Device Id 通常为 -1）。
_MEMORY_EVENT_NAME = "[memory]"
_CPU_DEVICE_TYPE = 0

# 本服务写入 profiler 的分块标记：ctc_chunk_<块号>_(recompute|backward)
_MARKER_RE = re.compile(r"^ctc_chunk_(\d+)_(recompute|backward)$")


class TraceFormatError(ValueError):
    """轨迹不合法：JSON 损坏/截断、无标记、标记交叠或同址未释放又分配。"""


# ---------------------------------------------------------------------------
# 流式 UTF-8 解码器：任意字节切分，输出与整段解码一致
# ---------------------------------------------------------------------------
class UTF8StreamDecoder:
    """增量 UTF-8 解码器。

    每次 :meth:`feed` 返回当前能解码出的全部完整字符；不完整的多字节序列
    （至多 3 个续字节）留到下次 :meth:`feed`。:meth:`finish` 时若仍有残留，
    说明输入在多字节字符中间被截断，抛出 :class:`TraceFormatError`。
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> str:
        if not chunk:
            return ""
        self._buf.extend(chunk)
        data = bytes(self._buf)
        # 找出末尾一个“尚未到齐的多字节字符”起始位置：从缓冲尾部回溯所有
        # 续字节 (0x80..0xBF)，再看前导字节声明的字符长度是否已满足。
        i = len(data)
        while i > 0 and 0x80 <= data[i - 1] <= 0xBF:
            i -= 1
        cut = len(data)
        if i > 0 and data[i - 1] >= 0xC0:
            lead = data[i - 1]
            need = (2 if lead < 0xE0 else
                    3 if lead < 0xF0 else
                    4 if lead < 0xF8 else 1)
            have = len(data) - (i - 1)
            if have < need:
                cut = i - 1   # 整个不完整字符留到下次 feed
        if cut <= 0:
            return ""
        head, tail = data[:cut], data[cut:]
        self._buf = bytearray(tail)
        try:
            return head.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TraceFormatError(f"UTF-8 解码失败：{exc}") from exc

    def finish(self) -> None:
        if self._buf:
            raise TraceFormatError(
                f"UTF-8 流在多字节字符中间截断（残留 {len(self._buf)} 字节）")


# ---------------------------------------------------------------------------
# 有界 JSON 扫描器：只认 traceEvents 数组，逐事件产出 dict，无关事件即弃
# ---------------------------------------------------------------------------
class _JSONScanner:
    """基于字符游标的流式 JSON 扫描器。

    支持顶层形态：``{"traceEvents": [ ... ], ...}`` 与裸 ``[ ... ]``。
    扫描器只在 ``traceEvents``（或裸数组）内部逐个抽取事件对象；顶层其它
    键整体跳过，事件之外的结构不驻留内存。
    """

    def __init__(self) -> None:
        self._buf = ""
        self._pos = 0
        self._eof = False
        # init -> top_object -> top_key -> top_colon -> (events|top_skip_value)
        # 裸数组直接 init -> events
        self._state = "init"
        self._was_bare_array = False
        self._pending_key: Optional[str] = None
        # 扫描器在 traceEvents 中见到的全部元素数（含读到即弃的无关事件）
        self.events_seen = 0

    def add_text(self, text: str) -> None:
        if text:
            self._buf += text

    def mark_eof(self) -> None:
        self._eof = True

    def _skip_ws(self) -> None:
        n = len(self._buf)
        while self._pos < n and self._buf[self._pos] in " \t\r\n":
            self._pos += 1

    def _need_more(self) -> bool:
        return self._pos >= len(self._buf) and not self._eof

    def _compact(self) -> None:
        if self._pos > 0:
            self._buf = self._buf[self._pos:]
            self._pos = 0

    def _ensure(self, n: int) -> bool:
        return len(self._buf) - self._pos >= n

    # -- 读取一个完整 JSON 值，返回其文本；不完整返回 None ------------------
    def _read_value_text(self) -> Optional[str]:
        self._skip_ws()
        if self._need_more():
            return None
        start = self._pos
        ch = self._buf[self._pos]
        if ch == '"':
            ok = self._scan_string()
        elif ch in "{[":
            ok = self._scan_container()
        else:
            ok = self._scan_literal()
        if not ok:
            self._pos = start
            return None
        return self._buf[start:self._pos]

    def _scan_string(self) -> bool:
        self._pos += 1  # 跳过开引号
        n = len(self._buf)
        while True:
            if self._pos >= n:
                return False
            c = self._buf[self._pos]
            if c == "\\":
                if self._pos + 1 >= n:
                    return False
                self._pos += 2
                continue
            if c == '"':
                self._pos += 1
                return True
            if ord(c) < 0x20:
                raise TraceFormatError("JSON 字符串中出现未转义控制字符")
            self._pos += 1

    def _scan_container(self) -> bool:
        open_ch = self._buf[self._pos]
        close_ch = "}" if open_ch == "{" else "]"
        depth = 0
        n = len(self._buf)
        while True:
            if self._pos >= n:
                return False
            c = self._buf[self._pos]
            if c == '"':
                if not self._scan_string():
                    return False
                continue
            if c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    self._pos += 1
                    return True
            self._pos += 1

    def _scan_literal(self) -> bool:
        start = self._pos
        n = len(self._buf)
        for lit in ("true", "false", "null"):
            if self._buf.startswith(lit, self._pos) and self._pos + len(lit) <= n:
                self._pos += len(lit)
                return True
        # 数字
        if self._pos < n and self._buf[self._pos] == "-":
            self._pos += 1
        if self._pos >= n:
            self._pos = start
            return False
        if self._buf[self._pos] == "0":
            self._pos += 1
        elif self._buf[self._pos].isdigit():
            while self._pos < n and self._buf[self._pos].isdigit():
                self._pos += 1
        else:
            raise TraceFormatError(f"非法 JSON 值，位置附近：{self._peek()}")
        if self._pos < n and self._buf[self._pos] == ".":
            self._pos += 1
            frac = self._pos
            while self._pos < n and self._buf[self._pos].isdigit():
                self._pos += 1
            if self._pos == frac:
                raise TraceFormatError("JSON 数字小数部分为空")
        if self._pos < n and self._buf[self._pos] in "eE":
            self._pos += 1
            if self._pos < n and self._buf[self._pos] in "+-":
                self._pos += 1
            exp = self._pos
            while self._pos < n and self._buf[self._pos].isdigit():
                self._pos += 1
            if self._pos == exp:
                raise TraceFormatError("JSON 数字指数部分为空")
        if self._need_more():
            self._pos = start
            return False
        return True

    def _peek(self, k: int = 24) -> str:
        return self._buf[self._pos:self._pos + k]

    # -- 主状态机（拉取式：每次调用处理到“产出一个相关事件”或“需要更多数据”）--
    def poll_event(self) -> Optional[tuple[int, dict[str, Any]]]:
        """返回 ``(原文件序号, 相关事件)``；当前缓冲不足时返回 None。

        序号对 traceEvents 中的**所有**元素（含读到即弃的无关事件）递增，
        因此同刻事件按 seq 排序即等于按原文件顺序。无关事件在内部即时丢弃，
        状态转换在同一轮循环内立即生效。
        """
        while True:
            self._skip_ws()
            if self._need_more():
                self._compact()
                return None

            if self._state == "init":
                ch = self._buf[self._pos]
                if ch == "{":
                    self._state = "top_key"
                    self._pos += 1
                    continue
                if ch == "[":
                    self._state = "events"
                    self._was_bare_array = True
                    self._pos += 1
                    continue
                raise TraceFormatError("轨迹顶层必须是 JSON 对象或数组")

            if self._state in ("top_object", "top_key", "top_colon",
                               "top_expect_array", "top_skip_value"):
                if self._state == "top_object":
                    self._state = "top_key"
                self._skip_ws()
                if self._pos >= len(self._buf):
                    self._compact()
                    return None
                ch = self._buf[self._pos]

                if self._state == "top_key":
                    if ch == "}":
                        self._pos += 1
                        self._state = "done"
                        continue
                    if ch == ",":
                        self._pos += 1
                        continue
                    key_text = self._read_value_text()
                    if key_text is None:       # 键字符串尚未到齐
                        self._compact()
                        return None
                    try:
                        key = json.loads(key_text)
                    except json.JSONDecodeError as exc:
                        raise TraceFormatError(f"顶层键解析失败：{exc}") from exc
                    self._pending_key = key
                    self._state = "top_colon"
                    continue

                if self._state == "top_colon":
                    if ch != ":":
                        raise TraceFormatError("JSON 对象缺少 ':'")
                    self._pos += 1
                    if self._pending_key == "traceEvents":
                        self._state = "top_expect_array"
                    else:
                        self._state = "top_skip_value"
                    continue

                if self._state == "top_expect_array":
                    if ch != "[":
                        raise TraceFormatError("traceEvents 必须是数组")
                    self._pos += 1
                    self._state = "events"
                    continue

                if self._state == "top_skip_value":
                    # 无关顶层键：整体跳过它的值（可能跨多次 feed）
                    if self._read_value_text() is None:
                        self._compact()
                        return None
                    self._state = "top_key"
                    continue

            if self._state == "events":
                self._skip_ws()
                if self._pos >= len(self._buf):
                    self._compact()
                    return None
                if self._buf[self._pos] == "]":
                    self._pos += 1
                    # 裸数组 => 结束；对象内 => 回到顶层键解析（处理 ',' / '}'）
                    self._state = "done" if self._was_bare_array else "top_key"
                    continue
                if self._buf[self._pos] == ",":
                    self._pos += 1
                    continue
                val_text = self._read_value_text()
                if val_text is None:
                    self._compact()
                    return None
                try:
                    ev = json.loads(val_text)
                except json.JSONDecodeError as exc:
                    raise TraceFormatError(f"traceEvents 元素解析失败：{exc}") from exc
                self.events_seen += 1   # 相关与无关元素都计数
                if isinstance(ev, dict) and self._is_relevant(ev):
                    return self.events_seen - 1, ev
                continue  # 无关事件：立即丢弃，不占常驻内存

            if self._state == "done":
                if self._eof:
                    return None
                # 还有缓冲但状态已结束 => 多余内容；否则等上游 EOF
                self._skip_ws()
                if self._pos >= len(self._buf):
                    self._compact()
                    return None
                raise TraceFormatError("轨迹在完整 JSON 值之后还有多余内容")

    @staticmethod
    def _is_relevant(ev: dict[str, Any]) -> bool:
        name = ev.get("name")
        if name == _MEMORY_EVENT_NAME:
            args = ev.get("args")
            return isinstance(args, dict) and args.get("Device Type") == _CPU_DEVICE_TYPE
        if isinstance(name, str):
            return _MARKER_RE.match(name) is not None
        return False

    def assert_complete(self) -> None:
        self._skip_ws()
        if self._state != "done":
            raise TraceFormatError("JSON 在完整结束前被截断")
        if self._pos < len(self._buf) and self._buf[self._pos:].strip():
            raise TraceFormatError("轨迹在完整 JSON 值之后还有多余内容")


# ---------------------------------------------------------------------------
# 事件规整
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _NormEvent:
    kind: str                       # "mem" 或 "mark"
    ts: float
    seq: int
    payload: dict[str, Any] = field(default_factory=dict)


def _normalize_event(ev: dict[str, Any], seq: int) -> Optional[_NormEvent]:
    """原始 trace 事件 -> 内部表示；字段缺失/类型错误的脏事件丢弃。"""
    name = ev.get("name")
    ts = ev.get("ts")
    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        return None
    ts = float(ts)
    if name == _MEMORY_EVENT_NAME:
        args = ev.get("args")
        if not isinstance(args, dict):
            return None
        addr = args.get("Addr")
        nbytes = args.get("Bytes")
        if isinstance(addr, bool) or not isinstance(addr, int):
            return None
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes == 0:
            return None
        return _NormEvent("mem", ts, seq, {"addr": addr, "bytes": nbytes})
    m = _MARKER_RE.match(str(name))
    if m:
        ph = ev.get("ph", "X")
        if ph != "X":  # 本服务导出的标记均为 complete(X) 事件
            return None
        dur = ev.get("dur")
        if not isinstance(dur, (int, float)) or isinstance(dur, bool) or dur < 0:
            return None
        return _NormEvent("mark", ts, seq,
                          {"chunk": int(m.group(1)), "phase": m.group(2),
                           "end_ts": ts + float(dur), "name": name})
    return None


# ---------------------------------------------------------------------------
# 有界收集器：内存最多 MAX_EVENTS 条，溢出写 JSONL 段文件
# ---------------------------------------------------------------------------
class _SpillCollector:
    """有界收集器：内存缓冲始终按 (ts, seq) 有序，满 MAX_EVENTS 落 JSONL 段。"""

    def __init__(self, tmp_dir: str) -> None:
        self._tmp_dir = tmp_dir
        self._buf: list[_NormEvent] = []
        self._runs: list[str] = []
        self.peak_temp_bytes = 0
        self._temp_bytes = 0
        self.max_buffered = 0

    def add(self, ev: _NormEvent) -> None:
        # 堆式插入：维持缓冲按 (ts, seq) 有序；单条插入 O(log n) 二分 + O(n) 搬移，
        # n 上限 4096，可接受，且保证不落盘的常见路径同样全局有序。
        key = (ev.ts, ev.seq)
        idx = bisect.bisect_left(self._buf, key,
                                  key=lambda e: (e.ts, e.seq))
        self._buf.insert(idx, ev)
        if len(self._buf) > self.max_buffered:
            self.max_buffered = len(self._buf)
        if len(self._buf) >= MAX_EVENTS:
            self._flush()

    def _flush(self) -> None:
        if not self._buf:
            return
        # _buf 已有序，直接落盘
        fd, path = tempfile.mkstemp(prefix="trace-run-", suffix=".jsonl",
                                    dir=self._tmp_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for e in self._buf:
                    f.write(json.dumps(_event_to_json(e), ensure_ascii=False))
                    f.write("\n")
        except BaseException:
            os.unlink(path)
            raise
        self._temp_bytes += os.path.getsize(path)
        self.peak_temp_bytes = max(self.peak_temp_bytes, self._temp_bytes)
        self._runs.append(path)
        self._buf = []

    def finalize(self) -> tuple[list[str], list[_NormEvent]]:
        # _buf 始终有序，无需再排
        return list(self._runs), list(self._buf)

    def release_run(self, path: str) -> None:
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        try:
            os.unlink(path)
        except OSError:
            pass
        self._temp_bytes -= size


def _event_to_json(e: _NormEvent) -> dict[str, Any]:
    return {"kind": e.kind, "ts": e.ts, "seq": e.seq, "payload": e.payload}


def _event_from_json(d: dict[str, Any]) -> _NormEvent:
    return _NormEvent(kind=d["kind"], ts=float(d["ts"]), seq=int(d["seq"]),
                      payload=d["payload"])


# ---------------------------------------------------------------------------
# k 路归并流：磁盘 JSONL 段 + 内存段，按 (ts, seq) 全局有序
# ---------------------------------------------------------------------------
class _MergedStream:
    def __init__(self, run_paths: list[str], mem_events: list[_NormEvent]) -> None:
        self._iters: list[Iterator[_NormEvent]] = []
        self._files: list[Any] = []
        for path in run_paths:
            f = open(path, "r", encoding="utf-8")
            self._files.append(f)

            def _file_iter(fh=f) -> Iterator[_NormEvent]:
                for line in fh:
                    yield _event_from_json(json.loads(line))

            self._iters.append(_file_iter())
        self._iters.append(iter(mem_events))

        self._heap: list[tuple[float, int, int]] = []
        self._heads: dict[int, _NormEvent] = {}
        for idx, it in enumerate(self._iters):
            nxt = next(it, None)
            if nxt is not None:
                self._heads[idx] = nxt
                heapq.heappush(self._heap, (nxt.ts, nxt.seq, idx))

    def __iter__(self) -> Iterator[_NormEvent]:
        return self

    def __next__(self) -> _NormEvent:
        if not self._heap:
            self.close()
            raise StopIteration
        _ts, _seq, idx = heapq.heappop(self._heap)
        ev = self._heads.pop(idx)
        nxt = next(self._iters[idx], None)
        if nxt is not None:
            self._heads[idx] = nxt
            heapq.heappush(self._heap, (nxt.ts, nxt.seq, idx))
        return ev

    def close(self) -> None:
        for f in self._files:
            try:
                f.close()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 块级计数器
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _ChunkCounters:
    alloc_count: int = 0
    alloc_bytes: int = 0
    freed_count: int = 0       # 到当前处理时刻，本块分配中已被释放的笔数
    freed_bytes: int = 0


# ---------------------------------------------------------------------------
# 流式分析器
# ---------------------------------------------------------------------------
class TraceAnalyzer:
    """有状态流式分析器：``feed_bytes`` 任意次，最后 ``finish`` 取报告。"""

    def __init__(self, tmp_dir: Optional[str] = None) -> None:
        self._decoder = UTF8StreamDecoder()
        self._scanner = _JSONScanner()
        self._tmp_dir = tmp_dir or tempfile.mkdtemp(prefix="trace-analyze-")
        self._owns_tmp = tmp_dir is None
        os.makedirs(self._tmp_dir, exist_ok=True)
        self._collector = _SpillCollector(self._tmp_dir)
        self.total_events_seen = 0
        self.relevant_events = 0
        self.memory_events = 0
        self.marker_events = 0

    # -- 输入 ---------------------------------------------------------------
    def feed_bytes(self, chunk: bytes) -> None:
        text = self._decoder.feed(chunk)
        if text:
            self._scanner.add_text(text)
        self._drain_scanner()

    def _drain_scanner(self) -> None:
        while True:
            polled = self._scanner.poll_event()
            if polled is None:
                return
            # 序号覆盖 traceEvents 全部元素（含无关事件），同刻排序即原文件顺序
            seq, ev = polled
            norm = _normalize_event(ev, seq)
            if norm is None:
                continue
            if norm.kind == "mem":
                self.memory_events += 1
            else:
                self.marker_events += 1
            self.relevant_events += 1
            self._collector.add(norm)

    def finish(self) -> dict[str, Any]:
        self._decoder.finish()          # 残留多字节 => 截断报错
        self._scanner.mark_eof()
        self._drain_scanner()
        self._scanner.assert_complete()  # 状态机未闭合 => 截断报错
        self.total_events_seen = self._scanner.events_seen

        run_paths, mem_events = self._collector.finalize()
        try:
            report = self._analyze(run_paths, mem_events)
        finally:
            for p in run_paths:
                self._collector.release_run(p)
            if self._owns_tmp:
                try:
                    os.rmdir(self._tmp_dir)
                except OSError:
                    pass

        report["bounded_resources"].update({
            "max_events_cap": MAX_EVENTS,
            "spill_run_files": len(run_paths),
            "peak_temp_file_bytes": self._collector.peak_temp_bytes,
            "max_buffered_events_observed": self._collector.max_buffered,
        })
        report["event_counts"].update({
            "total_trace_events_seen": self.total_events_seen,
            "relevant_events_processed": self.relevant_events,
            "memory_events": self.memory_events,
            "marker_events": self.marker_events,
        })
        return report

    # -- 归并分析 ------------------------------------------------------------
    def _analyze(self, run_paths: list[str],
                 mem_events: list[_NormEvent]) -> dict[str, Any]:
        os.makedirs(self._tmp_dir, exist_ok=True)
        stream = _MergedStream(run_paths, mem_events)

        intervals: list[dict[str, Any]] = []
        active: list[dict[str, Any]] = []
        chunk_first_start: dict[int, float] = {}
        chunk_order: list[int] = []
        counters: dict[int, _ChunkCounters] = {}

        # 存活分配：内存上限 MAX_EVENTS，超出下沉 sqlite 临时库
        fd, live_db_path = tempfile.mkstemp(prefix="live-", suffix=".sqlite",
                                            dir=self._tmp_dir)
        os.close(fd)
        live_db = sqlite3.connect(live_db_path)
        live_db.execute("PRAGMA journal_mode=MEMORY")
        live_db.execute("PRAGMA synchronous=OFF")
        live_db.execute(
            "CREATE TABLE live(addr INTEGER PRIMARY KEY, bytes INTEGER, "
            "chunk INTEGER, ts REAL, seq INTEGER)")
        # addr -> (bytes, chunk(-1 表示无块属主), ts, seq)
        live_mem: dict[int, tuple[int, int, float, int]] = {}
        try:
            return self._run_analysis(
                stream, live_db, live_db_path, live_mem,
                intervals, active, chunk_first_start, chunk_order, counters)
        finally:
            try:
                live_db.close()
            except sqlite3.Error:
                pass
            try:
                os.unlink(live_db_path)
            except OSError:
                pass

    def _run_analysis(self, stream: _MergedStream, live_db: sqlite3.Connection,
                      live_db_path: str,
                      live_mem: dict[int, tuple[int, int, float, int]],
                      intervals: list[dict[str, Any]],
                      active: list[dict[str, Any]],
                      chunk_first_start: dict[int, float],
                      chunk_order: list[int],
                      counters: dict[int, _ChunkCounters]) -> dict[str, Any]:
        # 待匹配分配的有界计数（live_mem 超 MAX_EVENTS 后下沉 live_db）
        live_db_count = 0
        peak_live = 0
        db_spill_events = 0

        def db_size() -> int:
            try:
                return os.path.getsize(live_db_path)
            except OSError:
                return 0

        peak_temp = max(self._collector.peak_temp_bytes, db_size())

        def refresh_peak() -> None:
            nonlocal peak_temp
            peak_temp = max(peak_temp, self._collector.peak_temp_bytes, db_size())

        def live_get(addr: int):
            if addr in live_mem:
                return live_mem[addr]
            if live_db_count:
                return live_db.execute(
                    "SELECT bytes, chunk, ts, seq FROM live WHERE addr=?",
                    (addr,)).fetchone()
            return None

        def live_put(addr: int, nbytes: int, owner: Optional[int],
                     ts: float, seq: int) -> None:
            nonlocal live_db_count, db_spill_events, peak_live
            owner_v = owner if owner is not None else -1
            if addr in live_mem or len(live_mem) < MAX_EVENTS:
                live_mem[addr] = (nbytes, owner_v, ts, seq)
            else:
                live_db.execute("INSERT INTO live VALUES(?,?,?,?,?)",
                                (addr, nbytes, owner_v, ts, seq))
                live_db_count += 1
                db_spill_events += 1
                live_db.commit()
            peak_live = max(peak_live, len(live_mem) + live_db_count)
            refresh_peak()

        def live_pop(addr: int):
            nonlocal live_db_count
            if addr in live_mem:
                return live_mem.pop(addr)
            if live_db_count:
                row = live_db.execute(
                    "SELECT bytes, chunk, ts, seq FROM live WHERE addr=?",
                    (addr,)).fetchone()
                if row is not None:
                    live_db.execute("DELETE FROM live WHERE addr=?", (addr,))
                    live_db_count -= 1
                    live_db.commit()
                    refresh_peak()
                    return row
            return None

        def owner_chunk(ts: float) -> Optional[int]:
            """该时间点落在哪个块的标记区间内（取最晚开始的活跃区间）。"""
            owner = None
            owner_start = None
            for iv in active:
                if iv["start_ts"] <= ts < iv["end_ts"]:
                    if owner_start is None or iv["start_ts"] > owner_start:
                        owner = iv["chunk"]
                        owner_start = iv["start_ts"]
            return owner

        finalized: list[dict[str, Any]] = []
        prev_chunk: Optional[int] = None
        unmatched_frees = 0
        address_reuses = 0

        def finalize_prev(next_chunk: int, boundary: float) -> None:
            nonlocal prev_chunk
            if prev_chunk is None:
                return
            pc = counters[prev_chunk]
            finalized.append({
                "chunk": prev_chunk,
                "next_chunk": next_chunk,
                "measured_at_next_chunk_start_ts": boundary,
                "allocations_in_chunk": pc.alloc_count,
                "allocated_bytes_in_chunk": pc.alloc_bytes,
                "surviving_allocations": pc.alloc_count - pc.freed_count,
                "surviving_bytes": pc.alloc_bytes - pc.freed_bytes,
                "freed_at_or_before_boundary_count": pc.freed_count,
                "freed_at_or_before_boundary_bytes": pc.freed_bytes,
            })

        # 输入已按 (ts, seq) 全局有序。逐时刻分组：同一 ts 的事件先收集，
        # 然后先处理该刻全部内存事件、再处理该刻全部标记，保证“恰在边界
        # 时刻释放”的分配在标记触发结算时已计入已释放。
        def process_memory(ev: _NormEvent) -> None:
            nonlocal unmatched_frees, address_reuses
            p = ev.payload
            addr, nbytes = p["addr"], p["bytes"]
            if nbytes > 0:
                if live_get(addr) is not None:
                    raise TraceFormatError(
                        f"同址未释放又分配：Addr={addr} 在 ts={ev.ts} 再次分配 "
                        f"{nbytes} 字节，但前一次分配尚未释放")
                owner = owner_chunk(ev.ts)   # 先定属主，再入库
                live_put(addr, nbytes, owner, ev.ts, ev.seq)
                if owner is not None:
                    c = counters.setdefault(owner, _ChunkCounters())
                    c.alloc_count += 1
                    c.alloc_bytes += nbytes
            else:
                row = live_pop(addr)
                if row is None:
                    unmatched_frees += 1   # 无对应分配的释放：略过
                    return
                alloc_bytes, alloc_chunk, _ts, _seq = row
                if alloc_chunk >= 0 and alloc_chunk in counters:
                    c = counters[alloc_chunk]
                    c.freed_count += 1
                    c.freed_bytes += alloc_bytes
                address_reuses += 1       # 该地址现在可被再次分配

        def process_marker(ev: _NormEvent) -> None:
            nonlocal prev_chunk
            p = ev.payload
            iv = {"chunk": p["chunk"], "phase": p["phase"],
                  "start_ts": ev.ts, "end_ts": float(p["end_ts"]),
                  "seq": ev.seq, "name": p["name"]}
            if iv["end_ts"] < iv["start_ts"]:
                raise TraceFormatError(f"标记 {p['name']} 的 dur 为负")
            active[:] = [a for a in active if a["end_ts"] > ev.ts]
            for a in active:  # 交叠：区间两两有交集即报错
                if iv["start_ts"] < a["end_ts"] and a["start_ts"] < iv["end_ts"]:
                    raise TraceFormatError(
                        f"标记交叠：{a['name']}[{a['start_ts']},{a['end_ts']}) "
                        f"与 {iv['name']}[{iv['start_ts']},{iv['end_ts']})")
            active.append(iv)
            active.sort(key=lambda x: x["end_ts"])
            intervals.append(iv)

            cid = iv["chunk"]
            if cid not in chunk_first_start:
                chunk_first_start[cid] = ev.ts
                chunk_order.append(cid)
                counters.setdefault(cid, _ChunkCounters())
                finalize_prev(cid, ev.ts)   # 新块开始 => 结算前一块
                prev_chunk = cid

        group_mem: list[_NormEvent] = []
        group_marks: list[_NormEvent] = []
        current_ts: Optional[float] = None

        def flush_group() -> None:
            for m in group_mem:
                process_memory(m)
            group_mem.clear()
            for mk in group_marks:
                process_marker(mk)
            group_marks.clear()

        for ev in stream:
            if current_ts is not None and ev.ts != current_ts:
                flush_group()
            current_ts = ev.ts
            if ev.kind == "mem":
                group_mem.append(ev)
            else:
                group_marks.append(ev)
        flush_group()
        stream.close()

        if not intervals:
            raise TraceFormatError(
                "轨迹中找不到任何 ctc_chunk_<i>_(recompute|backward) 标记")

        tail_report = None
        if prev_chunk is not None:
            pc = counters[prev_chunk]
            tail_report = {
                "chunk": prev_chunk,
                "next_chunk": None,
                "measured_at_next_chunk_start_ts": None,
                "allocations_in_chunk": pc.alloc_count,
                "allocated_bytes_in_chunk": pc.alloc_bytes,
                "surviving_allocations": pc.alloc_count - pc.freed_count,
                "surviving_bytes": pc.alloc_bytes - pc.freed_bytes,
                "freed_at_or_before_boundary_count": pc.freed_count,
                "freed_at_or_before_boundary_bytes": pc.freed_bytes,
            }

        marker_summary = {
            str(cid): {
                "first_start_ts": chunk_first_start[cid],
                "phases": sorted({iv["phase"] for iv in intervals
                                  if iv["chunk"] == cid}),
            }
            for cid in chunk_order
        }

        return {
            "status": "ok",
            "marker_convention": "ctc_chunk_<chunk_index>_(recompute|backward)",
            "processing_order": chunk_order,
            "chunk_reports": finalized,
            "last_chunk_report_at_trace_end": tail_report,
            "markers": marker_summary,
            "event_counts": {},
            "matching": {
                "unmatched_frees_skipped": unmatched_frees,
                "address_reuses_after_free_observed": address_reuses,
                "same_timestamp_tie_break": "原始文件事件序号 seq（同址同刻按原文件顺序）",
            },
            "bounded_resources": {
                "live_allocations_peak": peak_live,
                "live_spill_rows_in_sqlite": db_spill_events,
                "parser_temp_peak_bytes_including_sqlite": peak_temp,
                "temp_dir": self._tmp_dir,
            },
        }


# ---------------------------------------------------------------------------
# 便捷入口
# ---------------------------------------------------------------------------
def analyze_stream(chunks: Iterator[bytes],
                   tmp_dir: Optional[str] = None) -> dict[str, Any]:
    """对字节块迭代器做完整分析，返回报告 dict。"""
    analyzer = TraceAnalyzer(tmp_dir=tmp_dir)
    for part in chunks:
        analyzer.feed_bytes(part)
    return analyzer.finish()


def analyze_file(path: str, read_size: int = 65536,
                 tmp_dir: Optional[str] = None) -> dict[str, Any]:
    """分析磁盘上的 Chrome Trace JSON 文件（按 read_size 分块读取）。"""
    analyzer = TraceAnalyzer(tmp_dir=tmp_dir)
    with open(path, "rb") as f:
        while True:
            part = f.read(read_size)
            if not part:
                break
            analyzer.feed_bytes(part)
    return analyzer.finish()

"""流式 Chrome Trace 内存分析器的单元测试（pytest 与直接运行均可）。

覆盖任务书的全部语义条款：
  1. 按块号报告“本块分配到下一块开始仍存活”的笔数/字节，恰在边界时刻释放算已释放；
  2. 同址释放后可重用；同址同刻按原文件顺序；无对应分配的释放略过；
  3. 事件可乱序（按 (ts, seq) 归并）；任意字节切分（含多字节 UTF-8 切碎）结果一致；
  4. JSON 损坏/截断、无标记、标记交叠、同址未释放又分配 -> 只报错；
  5. 解析内存不随无关事件数增长；4096 上限触发外存归并；临时文件峰值被报告。
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.trace_analyzer import (  # noqa: E402
    MAX_EVENTS,
    TraceAnalyzer,
    TraceFormatError,
    analyze_stream,
)


# ---------------------------------------------------------------------------
# 轻量 trace 构造器
# ---------------------------------------------------------------------------
class TraceBuilder:
    """按“原文件顺序”累积事件，支持故意打乱顺序（乱序输入）。"""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def marker(self, chunk: int, phase: str, ts: float, dur: float) -> "TraceBuilder":
        self.events.append({
            "ph": "X", "cat": "user_annotation",
            "name": f"ctc_chunk_{chunk}_{phase}",
            "ts": ts, "dur": dur, "pid": 1, "tid": 1, "args": {},
        })
        return self

    def mem(self, ts: float, addr: int, nbytes: int) -> "TraceBuilder":
        self.events.append({
            "ph": "i", "cat": "cpu_instant_event", "s": "t",
            "name": "[memory]", "ts": ts, "pid": 1, "tid": 1,
            "args": {"Bytes": nbytes, "Addr": addr, "Device Type": 0,
                     "Device Id": -1, "Total Allocated": 0},
        })
        return self

    def noise(self, idx: int) -> "TraceBuilder":
        self.events.append({
            "ph": "X", "cat": "cpu_op", "name": f"aten::empty_{idx}",
            "ts": 0.0, "dur": 1.0, "pid": 1, "tid": 1,
            "args": {"Ev Idx": idx},
        })
        return self

    def gpu_mem(self, ts: float, addr: int, nbytes: int) -> "TraceBuilder":
        ev = self.mem(ts, addr, nbytes).events[-1]
        ev["args"]["Device Type"] = 1  # 非 CPU，必须被忽略
        return self

    def bytes(self, shuffled: bool = False,
              extra_top: dict | None = None) -> bytes:
        evs = list(self.events)
        if shuffled:
            rng = random.Random(7)
            rng.shuffle(evs)
        obj = {"traceEvents": evs, "schemaVersion": 1}
        if extra_top:
            obj.update(extra_top)
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _analyze_split(data: bytes, sizes: list[int], tmp: str) -> dict:
    analyzer = TraceAnalyzer(tmp_dir=tmp)
    pos = 0
    for s in sizes:
        analyzer.feed_bytes(data[pos:pos + s])
        pos += min(s, len(data) - pos)
    assert pos == len(data)
    return analyzer.finish()


def _fixed_sizes(total: int, size: int) -> list[int]:
    sizes = [size] * (total // size)
    if total % size:
        sizes.append(total % size)
    return sizes


def _all_cut_sizes(data: bytes) -> list[int]:
    return list(range(1, max(2, len(data) // 40) + 1))


# ---------------------------------------------------------------------------
# 1. 核心存活语义
# ---------------------------------------------------------------------------
def test_basic_survival_and_boundary_free(tmp_path: str) -> None:
    b = TraceBuilder()
    # 块1（处理顺序首块）：标记覆盖本块全部内存事件，区间 [100, 250)
    b.marker(1, "recompute", 100, 60)    # [100,160)
    b.marker(1, "backward", 160, 90)     # [160,250)
    b.mem(110, 0x1000, 1000)   # 块1 分配 A，活到下一块
    b.mem(120, 0x2000, 500)    # 块1 分配 B，在块2开始时刻被释放
    # 块2 起点 300
    b.marker(2, "recompute", 300, 60)
    b.mem(300, 0x2000, -500)   # 恰在下一块开始时刻释放 => 算已释放
    b.mem(310, 0x3000, 700)    # 块2 分配 C
    b.marker(2, "backward", 360, 40)
    data = b.bytes()

    rep = analyze_stream([data], tmp_dir=str(tmp_path))
    assert rep["processing_order"] == [1, 2]
    r1 = rep["chunk_reports"][0]
    assert r1["chunk"] == 1 and r1["next_chunk"] == 2
    assert r1["allocations_in_chunk"] == 2
    assert r1["allocated_bytes_in_chunk"] == 1500
    assert r1["surviving_allocations"] == 1     # 只有 A 存活
    assert r1["surviving_bytes"] == 1000
    assert r1["freed_at_or_before_boundary_count"] == 1
    # 最后一块（无下一块）：到 trace 结束仍存活
    tail = rep["last_chunk_report_at_trace_end"]
    assert tail["chunk"] == 2 and tail["next_chunk"] is None
    assert tail["surviving_allocations"] == 1
    assert tail["surviving_bytes"] == 700


def test_allocation_outside_markers_not_counted(tmp_path: str) -> None:
    b = TraceBuilder()
    b.mem(10, 0x1000, 999)       # 标记之前的分配：仍参与匹配，但不计入任何块
    b.marker(0, "recompute", 100, 50)
    b.mem(110, 0x2000, 300)
    b.marker(1, "recompute", 200, 50)
    b.mem(210, 0x1000, -999)    # 释放标记外分配 -> 略过块计数，不报错
    data = b.bytes()
    rep = analyze_stream([data], tmp_dir=str(tmp_path))
    r0 = rep["chunk_reports"][0]
    assert r0["allocations_in_chunk"] == 1
    assert r0["allocated_bytes_in_chunk"] == 300
    assert r0["surviving_allocations"] == 1


def test_unmatched_free_is_skipped(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 50)
    b.mem(110, 0x1000, 400)
    b.mem(120, 0x9999, -400)    # 无对应分配
    b.marker(1, "recompute", 200, 50)
    rep = analyze_stream([b.bytes()], tmp_dir=str(tmp_path))
    assert rep["matching"]["unmatched_frees_skipped"] == 1
    assert rep["chunk_reports"][0]["surviving_allocations"] == 1


def test_address_reuse_after_free(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 100)
    b.mem(110, 0xAAAA, 1000)   # 第一次分配
    b.mem(120, 0xAAAA, -1000)  # 释放
    b.mem(130, 0xAAAA, 600)    # 同址再分配（不同大小，模拟真实分配器行为）
    b.marker(1, "recompute", 300, 50)
    rep = analyze_stream([b.bytes()], tmp_dir=str(tmp_path))
    assert rep["matching"]["address_reuses_after_free_observed"] >= 1
    r0 = rep["chunk_reports"][0]
    # 两笔分配都在块0；第一笔已释放，第二笔（600）存活到块1开始
    assert r0["allocations_in_chunk"] == 2
    assert r0["allocated_bytes_in_chunk"] == 1600
    assert r0["surviving_allocations"] == 1
    assert r0["surviving_bytes"] == 600


def test_same_timestamp_tie_uses_file_order(tmp_path: str) -> None:
    # 同刻：先分配后释放（按原文件顺序）=> 到下一块开始前已释放
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 120)   # [100,220) 覆盖 200 时刻
    b.mem(200, 0x1000, 800)
    b.mem(200, 0x1000, -800)   # 同刻释放，seq 更大
    b.marker(1, "recompute", 300, 50)
    rep = analyze_stream([b.bytes()], tmp_dir=str(tmp_path))
    assert rep["chunk_reports"][0]["surviving_allocations"] == 0

    # 反向构造：同刻先释放一个早已存在的分配，再同址分配 => 新分配存活
    b2 = TraceBuilder()
    b2.marker(0, "recompute", 100, 120)
    b2.mem(150, 0x2000, 800)
    b2.mem(200, 0x2000, -800)
    b2.mem(200, 0x2000, 800)   # 同刻同址再分配，seq 在释放之后
    b2.marker(1, "recompute", 300, 50)
    rep2 = analyze_stream([b2.bytes()], tmp_dir=str(tmp_path))
    assert rep2["chunk_reports"][0]["surviving_allocations"] == 1
    assert rep2["chunk_reports"][0]["surviving_bytes"] == 800


def test_out_of_order_events_are_merged_by_ts_seq(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 50)
    b.mem(110, 0x1000, 1000)
    b.mem(120, 0x2000, 2000)
    b.mem(250, 0x1000, -1000)
    b.marker(1, "recompute", 300, 50)
    data = b.bytes(shuffled=True)   # 事件顺序被打乱
    rep = analyze_stream([data], tmp_dir=str(tmp_path))
    r0 = rep["chunk_reports"][0]
    assert r0["allocations_in_chunk"] == 2
    assert r0["surviving_allocations"] == 1      # 0x2000 存活
    assert r0["surviving_bytes"] == 2000


def test_arbitrary_byte_splits_are_identical(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 50)
    for i in range(20):
        b.mem(105 + i, 0x1000 + i * 16, 64)
    b.mem(180, 0x1010, -64)
    b.marker(1, "recompute", 300, 50)
    for i in range(10):
        b.mem(310 + i, 0x3000 + i * 16, 128)
    data = b.bytes()
    baseline = _analyze_split(data, [len(data)], str(tmp_path / "base"))
    for size in (1, 2, 3, 7, 13, 64, 127, 1024):
        rep = _analyze_split(data, _fixed_sizes(len(data), size),
                             str(tmp_path / f"s{size}"))
        assert rep["chunk_reports"] == baseline["chunk_reports"]
        assert rep["last_chunk_report_at_trace_end"] == \
            baseline["last_chunk_report_at_trace_end"]


def test_multibyte_utf8_split(tmp_path: str) -> None:
    # 顶层无关键里放多字节中文，制造被任意切碎的 UTF-8 序列
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 50)
    b.mem(110, 0x1000, 500)
    b.marker(1, "recompute", 200, 50)
    data = b.bytes(extra_top={"note": "中文标记-记忆内存-テスト"})
    baseline = analyze_stream([data], tmp_dir=str(tmp_path / "a"))
    for size in (1, 2, 3, 4, 5):
        rep = _analyze_split(data, _fixed_sizes(len(data), size),
                             str(tmp_path / f"u{size}"))
        assert rep["chunk_reports"] == baseline["chunk_reports"]


def test_bare_array_top_level(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 50)
    b.mem(110, 0x1000, 500)
    b.marker(1, "recompute", 200, 50)
    data = json.dumps(b.events).encode("utf-8")  # 裸数组
    rep = analyze_stream([data], tmp_dir=str(tmp_path))
    assert rep["chunk_reports"][0]["allocations_in_chunk"] == 1


# ---------------------------------------------------------------------------
# 2. 错误路径：只报错，不产出部分报告
# ---------------------------------------------------------------------------
def test_corrupted_json_raises(tmp_path: str) -> None:
    good = TraceBuilder().marker(0, "recompute", 1, 1).bytes()
    with pytest.raises(TraceFormatError):
        analyze_stream([good[: len(good) // 2]], tmp_dir=str(tmp_path))
    with pytest.raises(TraceFormatError):
        analyze_stream([b'{"traceEvents": [{"name": "[memory]"'],
                        tmp_dir=str(tmp_path))
    with pytest.raises(TraceFormatError):
        analyze_stream([b'{"traceEvents": ['], tmp_dir=str(tmp_path))


def test_no_markers_raises(tmp_path: str) -> None:
    b = TraceBuilder()
    b.mem(10, 0x1000, 100).mem(20, 0x1000, -100).noise(0)
    with pytest.raises(TraceFormatError, match="找不到任何"):
        analyze_stream([b.bytes()], tmp_dir=str(tmp_path))


def test_overlapping_markers_raises(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 100)   # [100,200)
    b.marker(0, "backward", 150, 100)    # [150,250) 交叠
    with pytest.raises(TraceFormatError, match="标记交叠"):
        analyze_stream([b.bytes()], tmp_dir=str(tmp_path))

    # 首尾相接（[100,200) 与 [200,300)）不算交叠
    b2 = TraceBuilder()
    b2.marker(0, "recompute", 100, 100)
    b2.marker(0, "backward", 200, 100)
    rep = analyze_stream([b2.bytes()], tmp_dir=str(tmp_path))
    assert rep["status"] == "ok"


def test_double_allocation_same_addr_raises(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 100)
    b.mem(110, 0x5000, 100)
    b.mem(120, 0x5000, 200)   # 未释放又分配
    with pytest.raises(TraceFormatError, match="同址未释放又分配"):
        analyze_stream([b.bytes()], tmp_dir=str(tmp_path))


def test_non_cpu_memory_events_ignored(tmp_path: str) -> None:
    b = TraceBuilder()
    b.gpu_mem(110, 0x7000, 9999)   # Device Type=1，应整体忽略
    b.marker(0, "recompute", 100, 50)
    b.marker(1, "recompute", 200, 50)
    rep = analyze_stream([b.bytes()], tmp_dir=str(tmp_path))
    assert rep["event_counts"]["memory_events"] == 0
    assert rep["chunk_reports"][0]["allocations_in_chunk"] == 0


# ---------------------------------------------------------------------------
# 3. 有界内存：无关事件不增长、4096 上限触发外存、峰值被报告
# ---------------------------------------------------------------------------
def test_memory_does_not_grow_with_irrelevant_events(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 50)
    b.mem(110, 0x1000, 100)
    for i in range(20000):       # 海量无关 cpu_op 事件
        b.noise(i)
    b.marker(1, "recompute", 200, 50)
    rep = analyze_stream([b.bytes()], tmp_dir=str(tmp_path))
    assert rep["event_counts"]["total_trace_events_seen"] >= 20000
    assert rep["event_counts"]["relevant_events_processed"] == 3
    assert rep["bounded_resources"]["max_buffered_events_observed"] <= MAX_EVENTS
    assert rep["bounded_resources"]["spill_run_files"] == 0


def test_spill_beyond_cap_and_merge(tmp_path: str) -> None:
    b = TraceBuilder()
    # 2 个标记 + 远超 4096 条相关内存事件（乱序写入，强制归并生效）
    b.marker(0, "recompute", 100, 10_000_000)
    n_alloc = MAX_EVENTS * 3
    for i in range(n_alloc):
        b.mem(1000 + i, 0x10000 + i * 8, 32)        # 全部存活
    b.marker(1, "recompute", 20_000_000, 50)
    data = b.bytes(shuffled=True)
    rep = analyze_stream([data], tmp_dir=str(tmp_path))
    br = rep["bounded_resources"]
    assert br["spill_run_files"] >= 2
    assert br["peak_temp_file_bytes"] > 0
    assert br["max_buffered_events_observed"] <= MAX_EVENTS
    r0 = rep["chunk_reports"][0]
    assert r0["allocations_in_chunk"] == n_alloc
    assert r0["surviving_allocations"] == n_alloc
    assert r0["surviving_bytes"] == n_alloc * 32
    # 临时文件已清理
    assert not any(f.startswith("trace-run-") for f in os.listdir(tmp_path))


def test_live_allocations_spill_to_sqlite(tmp_path: str) -> None:
    # 待匹配存活分配超过 4096：验证下沉路径与匹配仍然正确
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 10_000_000)
    n = MAX_EVENTS + 50
    for i in range(n):
        b.mem(1000 + i, 0x10000 + i * 8, 16)
    # 释放其中一部分（含已下沉到 sqlite 的地址）
    for i in range(0, n, 2):
        b.mem(5_000_000 + i, 0x10000 + i * 8, -16)
    b.marker(1, "recompute", 20_000_000, 50)
    rep = analyze_stream([b.bytes()], tmp_dir=str(tmp_path))
    br = rep["bounded_resources"]
    assert br["live_allocations_peak"] > MAX_EVENTS
    assert br["live_spill_rows_in_sqlite"] > 0
    r0 = rep["chunk_reports"][0]
    assert r0["allocations_in_chunk"] == n
    # range(0,n,2) 共释放 ceil(n/2) 笔，存活 = n - ceil(n/2) = floor(n/2)
    freed = (n + 1) // 2
    assert r0["freed_at_or_before_boundary_count"] == freed
    assert r0["surviving_allocations"] == n - freed
    assert r0["surviving_bytes"] == (n - freed) * 16


def test_split_consistency_with_spill(tmp_path: str) -> None:
    b = TraceBuilder()
    b.marker(0, "recompute", 100, 10_000_000)
    for i in range(MAX_EVENTS * 2 + 17):
        b.mem(1000 + (i % 997), 0x10000 + i * 8, 8)
    b.marker(1, "recompute", 20_000_000, 50)
    data = b.bytes()
    whole = analyze_stream([data], tmp_dir=str(tmp_path / "w"))
    # 1 字节一块（每个 feed 都不可能构成完整事件，验证增量缓冲）
    analyzer = TraceAnalyzer(tmp_dir=str(tmp_path / "s"))
    for ch in data:
        analyzer.feed_bytes(bytes([ch]))
    split = analyzer.finish()
    assert split["chunk_reports"] == whole["chunk_reports"]


# ---------------------------------------------------------------------------
# 4. 真实 profiler 轨迹（torch 可用时）端到端
# ---------------------------------------------------------------------------
def test_real_torch_trace_end_to_end(tmp_path: str) -> None:
    torch = pytest.importorskip("torch")
    from torch.profiler import ProfilerActivity, profile
    from app.ctc_chunk import run_profiled_verification

    req_path = os.path.join(ROOT, "examples",
                            "repeat_labels_across_chunks.json")
    req = json.loads(open(req_path, encoding="utf-8").read())
    trace_path = os.path.join(tmp_path, "real.json")
    result = run_profiled_verification(req, trace_path)
    assert result["legal_alignment"] is True
    assert result["comparison"]["passed"] is True

    rep = analyze_stream([open(trace_path, "rb").read()],
                         tmp_dir=str(tmp_path / "an"))
    # 两个块，处理顺序 [1, 0]（阶段 B 逆序）
    assert rep["processing_order"] == [1, 0]
    assert {m for cid in rep["markers"].values() for m in cid["phases"]} == \
        {"recompute", "backward"}
    assert len(rep["chunk_reports"]) == 1
    r1 = rep["chunk_reports"][0]
    assert r1["chunk"] == 1 and r1["next_chunk"] == 0
    assert r1["allocations_in_chunk"] > 0
    assert 0 <= r1["surviving_allocations"] <= r1["allocations_in_chunk"]
    assert rep["event_counts"]["memory_events"] > 0
    # 用任意字节切分再分析一次，结论必须一致
    data = open(trace_path, "rb").read()
    rep2 = _analyze_split(data, _fixed_sizes(len(data), 37),
                          str(tmp_path / "an2"))
    assert rep2["chunk_reports"] == rep["chunk_reports"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

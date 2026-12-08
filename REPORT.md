# 交付报告：分块 CTC 损失/梯度核对 + 跨块存活 CPU 分配的 Profiler 流式分析

- 交付时间：2026-12-08
- 技术栈：FastAPI 0.165.2 + Uvicorn 0.56.0 + CPU PyTorch 2.15.0+cpu（Python 3.11，x86_64）
- 启动方式：`docker compose up --build`（宿主 8000 端口）；本地等价验证用 venv + uvicorn
- 验收指标：
  1. 分块路 vs 一次 `CTCLoss(reduction='sum')` 的损失/梯度逐项绝对误差 ≤ 1e-6，
     实测主样例最大误差 7.3e-15；
  2. Profiler 标记 + 单次运行 Chrome Trace（`profile_memory=True`）+ 流式内存分析接口，
     按块号报告“本块分配到下一块开始仍存活”的笔数/字节。
- **自测：原 227 项 + 新增 15 项 = 242 项全过；pytest 22 项全过。**

---

## 一、本次新增功能（在既有核对服务之上）

### 1. PyTorch Profiler 分块标记与单次运行轨迹导出（`app/ctc_chunk.py`、`scripts/export_trace.py`）

- 阶段 B（逆序逐块）的两个区间分别用 `torch.profiler.record_function` 标记：
  - `ctc_chunk_<i>_recompute`：本块 α/β/D 对齐表重算与后验系数 `g`；
  - `ctc_chunk_<i>_backward`：仅本块声学头建图反传。
- 新增 `run_profiled_verification(raw, trace_path)`：以
  `profile(activities=[CPU], profile_memory=True)` 包裹**一次** `run_verification`，
  标记与内存事件来自同一次运行，`export_chrome_trace` 写盘。
- 实测主样例轨迹：`trace events=4051`、其中 `name="[memory]"` 的 CPU 内存事件
  **1366 条**、4 个分块标记（块 0/1 各 recompute+backward），文件约 1.1 MB。
- `scripts/export_trace.py` 一条命令导出并自检（缺内存事件/标记则非零退出）。

### 2. 流式 Chrome Trace 内存分析器（`app/trace_analyzer.py`）

- **流式 UTF-8 解码器**：任意字节边界喂入，只缓存至多 3 个不完整续字节；
  多字节字符被切碎与整段解码结果一致；末尾残留多字节按截断报错。
- **手写有界 JSON 扫描器**：只认 `traceEvents`（支持对象包裹与裸数组、顶层其它键、
  嵌套容器/字符串转义），逐事件抽取；非 `[memory]`/`ctc_chunk_*` 事件读到即弃，
  解析内存不随无关事件数增长。
- **有界 + 外存**：相关事件缓冲用二分插入维持 `(ts, seq)` 有序，满 **4096** 条写
  JSONL 临时段，分析时 k 路堆归并；待匹配存活分配超 4096 下沉临时 sqlite 库。
  临时文件峰值字节如实计入报告，请求结束（含报错）自动清理。
- **同址匹配语义**：正 `Bytes` 分配、负 `Bytes` 释放按 `Addr` 配对；同址释放后可
  再分配；同址同刻按原文件序号；无主释放略过；**同址未释放又分配只报错**。
- **乱序与边界**：按 `(ts, 原文件序号)` 全局归并；同一时刻先排空内存事件再处理
  标记，因此“恰在下一块开始时刻释放”的分配在结算时计为已释放。
- 只报错（`TraceFormatError`）：JSON 损坏/截断、无标记、标记交叠、同址未释放又分配。

### 3. 流式 API（`app/main.py`）

- `POST /memory/analyze`（别名 `/api/memory/analyze`）：`async` 路由用
  `request.stream()` 逐块消费请求体，逐块 `feed_bytes`，最后 `finish` 出报告；
  解析错误统一转 HTTP 400 结构化 `detail`。报告含 `chunk_reports`（每块到下一块
  开始的存活笔数/字节、边界前释放数）、`last_chunk_report_at_trace_end`、
  `matching`、`event_counts`、`bounded_resources`（含临时文件峰值字节）。
- 临时目录可用环境变量 `CTC_TRACE_TMPDIR` 覆盖，默认 `/tmp/ctc-trace-analyze`。

### 4. 样例与脚本（`examples/`）

- `memory_address_reuse_trace.json`：**地址复用**演示轨迹（事件故意乱序）：
  `Addr=0xA000` 先分配 1000 字节、释放，再同址分配 600 字节（不同大小，模拟 CPU
  缓存分配器），后者留到下一块；`Addr=0xB000` 的 400 字节恰在下一块开始时刻释放。
- `send_memory_trace.sh`：一键发送并打印跨块存活/复用/有界资源结论。

---

## 二、实测结果

### 1. 真实 profiler 轨迹的跨块存活（主样例，2 块、targets=[3,3]）

阶段 B 逆序处理，处理顺序为块 1 → 块 0：

| 块 | 本块分配 | 到下一块开始仍存活 | 边界前已释放 |
|---|---|---|---|
| 块 1 → 块 0 | 207 笔 / 12,826 B | **4 笔 / 456 B** | 203 笔 / 12,370 B |
| 块 0（末块，无下一块，轨迹结束口径） | 221 笔 / 13,388 B | 0 笔 / 0 B | 221 笔 / 13,388 B |

- `address_reuses_after_free_observed = 683`（真实 CPU 分配器的同址复用次数），
  `unmatched_frees_skipped = 0`；
- `total_trace_events_seen=4051`、`relevant=1370`（1366 内存 + 4 标记），
  缓冲观测峰值 1370 ≤ 4096，未触发外存（`spill_run_files=0`）。

### 2. 任意字节切分一致性（真实 1.1 MB 轨迹）

对同一轨迹分别按 **1/2/7/64/100/4096/100000 字节**切块喂入，`chunk_reports` 与
末块报告与整文件分析**逐项相同**（1 字节一块即 1,144,379 次 feed 也一致）；
另在含中文多字节的顶层键上按 1–5 字节切碎，UTF-8 解码与结论一致。

### 3. HTTP 流式与错误路径（真实 uvicorn 进程，非仅 TestClient）

- 整文件 `POST /memory/analyze` → 200，存活 4 笔/456 B；
- httpx 真正 `Transfer-Encoding: chunked`（每块 333 B）→ 200，结论一致，
  `request.streaming=true`、`bytes_received=1144378`；
- 截断 JSON → 400 `trace_format_error`；无标记 → 400；标记交叠 → 400；
  同址未释放又分配 → 400；无主释放 → 200 且 `unmatched_frees_skipped=1`。

### 4. 有界外存路径（13,502 条相关事件、乱序，HTTP 实测）

- 9,000 笔分配 + 4,500 笔释放 + 2 标记，shuffle 后上传（约 1.6 MB）：
  `spill_run_files=3`、`peak_temp_file_bytes=1,056,274`、
  `max_buffered_events_observed=4096`（精确封顶）、
  sqlite 下沉 4,904 行、`live_allocations_peak=9000`；
- 存活笔数 4,500 与手算 `N - ceil(N/2)` 一致；请求结束临时文件残留 **0**。

### 5. 地址复用样例（乱序输入）

块 1 三笔分配合计 2,000 B（A:1000 已释放、A 同址再分配 600、B:400 边界时刻释放），
到块 0 开始**仅 1 笔/600 B 存活**，边界前已释放 2 笔；末块 0 的 250 B 在轨迹结束存活。

### 6. 回归与编译

- `python -m app.selfcheck`：**242 项全过**（原 CTC 227 项数值结论不变，
  主样例 loss 差 0、dW 7.3e-15、db 1.8e-15，对齐峰值 1136 B、重算 24 帧）；
- `pytest tests/`：**22 项全过**（CTC 3 + 轨迹分析 19）；
- 全部 Python 文件 `py_compile` 通过。

---

## 三、余项与限制（如实说明）

1. **本沙箱无 Docker CLI/daemon**（`which docker` 为空、无 sudo），未实跑
   `docker compose build/up`。Dockerfile/compose 沿用已验证的标准写法且无需为本次
   改动修改（`COPY app`、`COPY examples` 已覆盖新文件，依赖不变）；应用已在**完全
   相同的依赖版本**下用 venv + 真实 uvicorn 完成 HTTP 实测。交付环境
   `docker compose up --build` 后运行 `./examples/send_example.sh` 与
   `./examples/send_memory_trace.sh` 即可复核。
2. 本机 torch 为按交付版本 `2.15.0+cpu` 从官方 CPU 索引安装（沙箱初始无 pip/venv，
   经 get-pip + virtualenv 引导到 `/tmp/ctc-venv`）；运行期的 NumPy 缺失警告不影响
   本服务（未使用 numpy）。
3. 标记约定固定为 `ctc_chunk_<i>_(recompute|backward)`；分析器只认 complete(`ph=X`)
   标记。若评测方使用 B/E 配对事件或不同命名，适配集中在 `trace_analyzer.py` 的
   `_MARKER_RE` 与 `_normalize_event`。
4. 存活口径以“标记区间内发生的分配”为属主；标记区间外的分配仍参与同址匹配（避免
   误报双重分配），但不计入任何块。地址按 `Addr` 精确相等配对（与 profiler 事件
   口径一致），不做区间/包含匹配。
5. 4096 上限为题目要求的固定常量（`MAX_EVENTS`）；外存归并使内存与总事件数解耦，
   代价是大轨迹产生等量级临时文件，峰值字节已在报告中公开。
6. 服务为内网核对工具，未加鉴权/限流；`/memory/analyze` 为同步 CPU 解析在线程池
   调度的 async 路由中运行，超大请求受 uvicorn/反代请求体与超时策略约束。
7. 按约定未自行创建 git commit；全部交付物位于 `/workspace` 工作树。

---

## 四、复现实验命令

```bash
# 自测（不需要 Docker）
/tmp/ctc-venv/bin/python -m app.selfcheck     # 242 项
pytest -q tests/                              # 22 项

# 1) 导出单次运行的 Chrome Trace（profile_memory=True）
python scripts/export_trace.py \
    --request examples/repeat_labels_across_chunks.json --out /tmp/ctc-trace.json

# 2) 启动服务并做流式内存分析
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl -sS -X POST http://127.0.0.1:8000/memory/analyze \
    -H 'Content-Type: application/json' --data-binary @/tmp/ctc-trace.json | python3 -m json.tool

# 3) 地址复用样例（含边界时刻释放、乱序）
./examples/send_memory_trace.sh

# 交付启动
docker compose up --build
```

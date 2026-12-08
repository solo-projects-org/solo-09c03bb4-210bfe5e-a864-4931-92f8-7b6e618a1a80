# CTC 分块训练核对接口（FastAPI + CPU PyTorch）

长录音切成多块送入线性声学头后，用本服务核对**分块 CTC 的损失与声学头梯度**是否与
**整段训练**一致。两路使用同一组线性声学头初值，默认 float64 计算，损失与 `W/b`
梯度逐项绝对误差 **≈ 1e-15（验收阈值 1e-6）**。

## 1. 核对了什么

- **参考路**：跳过每块块尾补齐帧 → 按时间拼接全部有效帧 → 一次
  `F.log_softmax` + `F.ctc_loss(reduction='sum')` 前向/反传，得到参考损失与
  声学头 `weight/bias` 梯度（与训练组整段做法完全一致）。
- **分块路**：特征块按时间顺序逐块过同一线性头；CTC 展开标签
  `z=[0,y0,0,y1,…,0]`（`0` 为空白）的前向对齐状态（log-α 边界向量）**跨块延续**；
  不拼接整段声学输出；梯度阶段逐块重算该块 α/β 对齐表，用前后向后验系数
  `g[t,c]=∂L/∂logp[t,c]` 构造块内代理标量 `(g·logp_chunk).sum()`，**只让当前块的
  声学头建图反传**并累加梯度，随后立即释放该块反传图——任一时刻至多保留一块声学头
  的反传图。
- **CTC 重复标签规则**：相邻相同目标标签（如 `[3,3]`）在对齐中必须由空白帧隔开
  （DP 中两格跳转仅在相邻目标标签不同时合法；相同标签必须经过中间空白状态）。
  最少有效帧数 = `L + 相邻相同标签对数`；帧数不足时返回 `legal_alignment=false`、
  中文原因与空梯度，并报告参考 CTCLoss 的 inf 判定。
- 响应同时给出**对齐状态峰值字节数** `alignment_state_peak_bytes` 与
  **为求梯度重算的对齐帧数** `recomputed_alignment_frames`（= 2·T：每帧重算 α 行
  与 β/D 行各一次），以及字节记账明细。

## 2. 启动

### 方式 A：Docker Compose（交付要求）

```bash
docker compose up --build        # 首次会安装 CPU 版 torch 与依赖
# 服务监听 http://localhost:8000
curl http://localhost:8000/health
```

健康检查通过后发送随附的「重复标签跨块」请求：

```bash
./examples/send_example.sh
# 或直接：
curl -sS -X POST http://localhost:8000/verify \
  -H 'Content-Type: application/json' \
  --data-binary @examples/repeat_labels_across_chunks.json | python3 -m json.tool
```

也可打开交互式文档：http://localhost:8000/docs （路径 `/verify` 与别名
`/api/ctc/verify` 等价）。

### 方式 B：本地 Python 环境（无 Docker 时用于自测）

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

自测（242 项断言，含随机矩阵、独立 `nn.CTCLoss` 参考、非法对齐、HTTP 层、
Profiler 标记与流式内存分析）：

```bash
./run_tests.sh
# 或：python -m app.selfcheck --write-expected
```

重新生成示例请求与期望响应：

```bash
python scripts/make_example.py
```

## 3. 请求格式（`POST /verify`）

```json
{
  "blank": 0,
  "precision": "float64",
  "tolerance": 1e-6,
  "targets": [3, 3],
  "head": {
    "weight": [[0.10, -0.21, 0.03, 0.07], "... 共 V 行，每行 D 列（nn.Linear 约定 [V,D]）"],
    "bias":  [0.01, -0.02, "... 共 V 个"]
  },
  "chunks": [
    {"name": "chunk-0", "features": [[...D 个数...], "... 共 rows 行"], "valid_frames": 6},
    {"name": "chunk-1", "features": [[...]], "valid_frames": 6}
  ]
}
```

字段约定与容错：

| 字段 | 说明 |
|---|---|
| `chunks[]` | 按时间排列的特征块；每块 `features` 为 `[行数, D]`，`valid_frames` 为有效帧数，**尾部 `rows-valid_frames` 帧视为补齐跳过**；省略 `valid_frames` 表示全部有效。 |
| `targets` | 整段非空目标标签，整数，取值 `1..V-1`；`0` 专作空白，不得出现在 targets 中。 |
| `head.weight` | 两路共用的声学头初值，PyTorch `nn.Linear` 约定形状 `[V, D]`；也接受 `[D, V]`（自动转置）。`head.bias` 形状 `[V]`，省略则为零偏置。 |
| 省略 `head` | 可用 `seed`（默认 20261208）与 `vocab_size` 确定性生成同一初值供两路使用（便于无 fixture 联调）。 |
| `precision` | `float64`（默认，保证 1e-6）或 `float32`。 |
| 兼容别名 | `feature_chunks/blocks/segments`、`target/labels`、`valid_frames` 顶层列表、`weight/W` 顶层字段等；详见 `app/ctc_chunk.py::normalize_payload`。 |

### 随附样例

- `examples/repeat_labels_across_chunks.json` — **重复标签跨块**主请求：
  targets=`[3,3]`，两个块有效帧 `[6,6]`（原始行数 8/7，分别跳过 2/1 个补齐帧），
  D=4、V=7，固定随机头与特征；期望结论 `passed=true`，最大误差约 `7.3e-15`。
- `examples/expected_response.json` — 该请求的完整实测响应（由 `app.selfcheck
  --write-expected` 生成，含两路全量梯度）。
- `examples/illegal_repeated_labels_too_few_frames.json` — 非法对齐样例：
  targets=`[5,5]` 至少需 3 帧而有效帧仅 2，返回原因与空梯度。
- `examples/send_example.sh` — 一键发送主样例并打印结论。

## 4. 响应要点

```jsonc
{
  "legal_alignment": true,
  "loss": {"chunked_sum": 15.850800310296796, "reference_sum": 15.850800310296796,
           "abs_diff": 0.0},
  "gradients": {
    "weight": {"chunked": [[...]], "reference": [[...]], "shape": [7,4],
               "max_abs_diff": 7.3e-15, "elements_within_tolerance": 28, "elements_total": 28},
    "bias":   { "...": "..." }
  },
  "comparison": {"tolerance": 1e-6, "max_abs_error_overall": 7.3e-15, "passed": true},
  "alignment": {
    "expanded_target_length": 5,
    "alignment_state_peak_bytes": 1136,
    "recomputed_alignment_frames": 24,
    "recompute_breakdown": {"forward_alpha_rows_recomputed": 12,
                            "backward_beta_rows_recomputed": 12},
    "max_concurrent_acoustic_head_backprop_graphs": 1,
    "full_acoustic_output_concatenated_in_chunked_path": false
  }
}
```

非法对齐时 HTTP 仍为 200，体为 `legal_alignment=false`、`reason`（中文原因）、
`loss=null`、`gradients={"weight":[],"bias":[]}`、`comparison=null`，并保留对齐诊断。
请求结构错误返回 HTTP 400。

## 4b. 分块 CTC 跨块存活 CPU 分配分析（Profiler + 流式轨迹接口）

训练员关心的问题：**分块 CTC 反传时，上一块分配的 CPU 张量有多少留到了下一块。**
本服务用 PyTorch Profiler 给每块的重算/反传打标记，再由一个**流式**轨迹分析接口
按时间匹配 CPU 分配与释放，按块号给出跨块存活的笔数与字节数。

### 标记与轨迹导出

- 阶段 B 每块的“对齐表重算”和“声学头反传”分别由
  `torch.profiler.record_function` 标记为
  `ctc_chunk_<i>_recompute` / `ctc_chunk_<i>_backward`（complete 事件，见
  `app/ctc_chunk.py` 的 `run_profiled_verification`）。
- 用 `profile(activities=[CPU], profile_memory=True)` 包裹**一次**
  `run_verification`，CPU 张量的分配/释放写成 `name="[memory]"` 的
  `cpu_instant_event`，字段为 `args.Addr` 与带符号 `args.Bytes`
  （正=分配，负=释放；`Device Type=0` 即 CPU）。

导出单次运行的 Chrome Trace JSON：

```bash
python scripts/export_trace.py \
    --request examples/repeat_labels_across_chunks.json \
    --out /tmp/ctc-trace.json
# 输出：trace events=4051 memory_events=1366 markers=[ctc_chunk_0/1_recompute/backward]
```

### 流式分析接口 `POST /memory/analyze`（别名 `/api/memory/analyze`）

请求体是 Chrome Trace 的 **UTF-8 JSON**，按任意字节边界流式读入并增量解析，
不要求一次载入整文件：

```bash
# 整文件
curl -sS -X POST http://localhost:8000/memory/analyze \
    -H 'Content-Type: application/json' \
    --data-binary @/tmp/ctc-trace.json | python3 -m json.tool

# 分块传输（服务端 request.stream() 逐块消费）
curl -sS -X POST http://localhost:8000/api/memory/analyze \
    -H 'Transfer-Encoding: chunked' -H 'Content-Type: application/json' \
    --data-binary @/tmp/ctc-trace.json
```

### 匹配与报告口径

- 按 `[memory]` 事件的 `Addr` 配对分配（正 `Bytes`）与释放（负 `Bytes`）；
  **同址释放后该地址可再次分配**；同址同刻按**原文件顺序**处理；
  没有对应分配的释放直接略过（计数 `unmatched_frees_skipped`）。
- 事件**可乱序**：内部按 `(ts, 原文件序号)` 归并，乱序输入与有序输入同结果。
- 按块号报告：本块标记区间内的分配中，到“下一块开始”时刻仍存活的**笔数与字节数**；
  **恰在该时刻释放的算已释放**（同一时刻先排空内存事件、再处理标记）。
  处理顺序的最后一块没有下一块，单独给出轨迹结束时的存活（`last_chunk_report_at_trace_end`）。
- 只报错（HTTP 400，不出部分报告）的情形：**JSON 损坏/截断、无标记、标记交叠、
  同址未释放又分配**。

### 有界内存（不随无关事件数增长）

- 扫描器逐事件抽取，`[memory]` 与 `ctc_chunk_*` 之外的事件读到即弃；
  相关事件与待匹配分配在内存中**最多各留 4096 条**（`MAX_EVENTS`）。
- 相关事件超 4096：按 `(ts, seq)` 排序写 JSONL 临时段，分析时 k 路归并；
  待匹配存活分配超 4096：下沉到临时 sqlite 库。报告 `bounded_resources`
  回传外存段数、缓冲观测上限与**临时文件峰值字节** `peak_temp_file_bytes`，
  临时文件在请求结束（含报错）后自动清理。

### 随附的“地址复用”请求

```bash
./examples/send_memory_trace.sh
# 轨迹 examples/memory_address_reuse_trace.json（事件故意乱序）演示：
#   Addr=0xA000 先分配 1000、释放，再同址分配 600（不同大小），后者存活；
#   Addr=0xB000 的 400 字节恰在下一块开始时刻释放（算已释放）。
```

## 5. 代码结构

```
app/
  main.py          # FastAPI 路由：/health、/、/verify(+别名)、/memory/analyze(+别名)
  ctc_chunk.py     # 请求归一化、CTC DP、跨块边界、逐块重算/反传、Profiler 标记与导出
  trace_analyzer.py# 流式 UTF-8/JSON 扫描、有界外存归并、同址匹配与跨块存活分析
  selfcheck.py     # 交付前自测（python -m app.selfcheck，242 项）
scripts/
  make_example.py  # 确定性生成 examples/ 下 CTC 请求
  export_trace.py  # 导出单次运行的 Chrome Trace（profile_memory=True）
examples/          # CTC 请求/期望响应、内存地址复用轨迹与两个发送脚本
tests/             # pytest 回归（CTC 3 项 + 轨迹分析 19 项）
Dockerfile / docker-compose.yml / requirements.txt / .dockerignore
run_tests.sh
REPORT.md          # 交付报告：完成内容、实测结果、余项
```

## 6. 实现要点与正确性依据

- DP 递推与 PyTorch `F.ctc_loss`、暴力枚举所有对齐路径三者在数十个用例上损失完全
  一致（含非法 inf）；自测中另有独立的 `nn.Linear + nn.CTCLoss(sum)` 端到端反传
  参考，分块路 `W/b` 梯度与其最大偏差 ~1e-14。
- 分块边界消息：阶段 A 前向扫描只携带每块末尾 `A` 向量（`K·U` 个 float）；梯度阶段
  逆序处理，用后一块 `C[0]` 作 β 边界重算当前块 `D` 表，用 `a_end[i-1]` 重算 `A`
  表，因此块内每行 DP 与整段 DP 逐行等价。
- 梯度等价性：`L=-logZ`，`∂L/∂logp[t,c]=-Σ_{u:z[u]=c} exp(A+D-logZ)`；把该系数
  作为常数与块内 `log_softmax(head(f_i))` 做代理内积再反传，链式法则给出的正是
  `∂L/∂W、∂L/∂b`，且每块图用完即释放。
- 全程 CPU、默认 float64；未使用 GPU。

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

自测（227 项断言，含随机矩阵、独立 `nn.CTCLoss` 参考、非法对齐、HTTP 层）：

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

## 5. 代码结构

```
app/
  main.py          # FastAPI 路由：/health、/、/verify、/api/ctc/verify
  ctc_chunk.py     # 请求归一化、CTC DP、跨块边界消息、逐块重算与梯度累加、参考路、计量
  selfcheck.py     # 交付前自测（python -m app.selfcheck）
scripts/
  make_example.py  # 确定性生成 examples/ 下请求
examples/          # 重复标签跨块请求、非法样例、期望响应、发送脚本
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

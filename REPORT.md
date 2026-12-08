# 交付报告：长录音分块 CTC 与整段 CTC 的损失/梯度核对接口

- 交付时间：2026-12-08
- 技术栈：FastAPI 0.165.2 + Uvicorn 0.56.0 + CPU PyTorch 2.15.0+cpu（Python 3.11，x86_64）
- 启动方式：`docker compose up --build`（宿主 8000 端口）；本地等价验证用 venv + uvicorn
- 验收指标：分块路 vs 去除补齐帧后一次 `CTCLoss(reduction='sum')` 前向/反传的损失与
  声学头 `W/b` 梯度，逐项绝对误差 ≤ 1e-6。**实测主样例最大误差 7.3e-15，227 项自测全过。**

---

## 一、完成内容

### 1. 可运行的核对服务（`app/`）

- `app/main.py`：FastAPI 应用。
  - `GET /health`：服务/ torch 版本/线程数健康检查（Compose healthcheck 使用）。
  - `GET /`：服务说明与端点列表；`/docs` 提供 Swagger。
  - `POST /verify`（别名 `/api/ctc/verify`、`/ctc/verify`、`/api/verify`）：执行核对。
  - 请求结构错误返回 400；无合法对齐返回 HTTP 200 且 `legal_alignment=false`。
- `app/ctc_chunk.py`：核心引擎，纯 CPU/torch 实现，含
  - 宽容的请求归一化（`chunks/feature_chunks/blocks/...`、`targets/labels/...`、
    `head.weight` 的 `[V,D]` 与 `[D,V]` 两种约定、顶层 `valid_frames`、省略 head 时按
    `seed` 确定性生成同一初值等）；
  - CTC 展开标签 `z=[0,y0,0,y1,…,0]`（`U=2L+1`）的 log 空间前向/后向 DP（向量化行递推），
    递推语义与 PyTorch CTC、暴力枚举对齐三方一致；
  - **跨块对齐延续**：阶段 A 前向扫描只携带每块末尾 log-α 边界向量；梯度阶段逆序处理，
    用后一块 `C[0]` 作 β 边界重算当前块 α/β 表；
  - **分块梯度等价**：由前后向表得逐帧系数 `g[t,c]=∂L/∂logp[t,c]`，对当前块构造
    `(g·log_softmax(head(f_chunk))).sum()` 代理标量并 `autograd.grad`，逐块累加
    `W/b` 梯度后立即释放该块图——代码中每次迭代只新建一块的头图，
    `autograd.grad` 默认释放图，响应回传 `max_concurrent_acoustic_head_backprop_graphs=1`
    与 `full_acoustic_output_concatenated_in_chunked_path=false`；
  - 参考路：有效帧拼接后一次 `log_softmax + F.ctc_loss(reduction='sum')` 前向/反传；
  - 合法性判定与中文原因（含最少帧数公式 `L + 相邻相同标签对数`）；
  - 对齐状态字节计量 `AlignmentMemoryMeter` 与重算帧计数。
- `app/selfcheck.py`：227 项断言的交付自测（`python -m app.selfcheck [--write-expected]`）。

### 2. Docker Compose 交付（仓库根）

- `Dockerfile`：`python:3.11-slim-bookworm` + `libgomp1`（CPU torch OpenMP 依赖），
  先从 PyTorch CPU 索引安装实测同版本 `torch==2.15.0+cpu`，再装 `requirements.txt`
  （fastapi/pydantic/uvicorn/httpx 钉版本），内置 `HEALTHCHECK`，
  `CMD uvicorn app.main:app --host 0.0.0.0 --port 8000`。
- `docker-compose.yml`：服务 `ctc-chunk-verify`，端口 `8000:8000`，
  `CTC_TORCH_THREADS=4`，带 healthcheck 与 `restart: unless-stopped`。
- `.dockerignore`、`requirements.txt`、`run_tests.sh`。

### 3. 重复标签跨块 API 请求与证据（`examples/`）

- `repeat_labels_across_chunks.json`：**题目要求的附样例**。
  - `targets=[3,3]`（相邻重复标签，对齐中必须有空白帧隔开）；
  - 两个按时间排列的块：块 0 原始 8 行、`valid_frames=6`（跳 2 补齐帧），
    块 1 原始 7 行、`valid_frames=6`（跳 1 补齐帧），总有效帧 T=12；
  - D=4、V=7，随请求携带两路共用的确定性线性头 `weight[7,4]` 与 `bias[7]`；
  - 重复标签的 CTC 对齐状态跨越两块边界延续。
- `expected_response.json`：该请求的完整实测响应（含两路全量梯度与逐项误差）。
- `illegal_repeated_labels_too_few_frames.json`：无合法对齐样例（`[5,5]` 至少 3 帧，
  实际 T=2）。
- `send_example.sh`：一键 curl 发送主样例并打印核对结论。
- `scripts/make_example.py`：确定性重新生成上述请求。
- `tests/test_ctc_verify.py`：pytest 回归入口；`tests/selfcheck_output.log`：最终自测日志。
- `README.md`：接口契约、启动方式、算法与口径说明。

---

## 二、实测结果

### 1. 交付自测（最终代码，`./run_tests.sh`）

```
SELF-CHECK ALL PASSED: 227 checks   (exit 0)
主样例最大绝对误差: loss=0.000e+00 dW=7.327e-15 db=1.776e-15
主样例对齐峰值字节: 1136；重算对齐帧数: 24
```

覆盖：

- 主样例及 18 个构造/随机用例（单标签 T=1、不同标签最小 T=L、重复对最小帧、
  三重重复、3/4 块切分、长目标 L=48 含多组重复、seeded 随机目标/切块/补齐）；
- 每个合法用例都与**独立评分参考** `nn.Linear + nn.CTCLoss(reduction='sum')`
  端到端反传得到的 `weight.grad/bias.grad` 比较，偏差均在 ~1e-14；
- 补齐不变性：同一有效数据增加 6 个补齐行后，损失差 0、W 梯度最大差 0；
- 字段别名与 `(D,V)` 权重约定：误差 2.2e-16；
- float32 路径样例最大误差 7.15e-7（仍 < 1e-6；接口默认 float64 以保证余量）；
- 非法对齐：样例返回原因「…相邻相同标签 1 对…至少需要 3 个有效帧…T=2」、
  `gradients={"weight":[],"bias":[]}`、`recomputed_alignment_frames=0`、
  峰值字节 440，且参考 `F.ctc_loss` 前向为 inf，判定一致；
  `[1,1,1]` 仅 1 帧返回「至少需要 5」；
- FastAPI `TestClient`：`/health` 200、`POST /verify` 主样例 200 且 `passed=true`、
  `/api/ctc/verify` 非法样例 200 `legal_alignment=false`、targets 含 0 与空 chunks
  均 400。

DP 正确性的独立验证（开发期原型，`/tmp/ctc-work/proto_ctc2.py`）：在 14 组
`(目标, 帧数)` 上，自实现 DP 损失与**暴力枚举全部对齐路径**、与 `F.ctc_loss`
三者完全相同（非法情形同为 inf），前向/后向 `logZ` 一致性 ~1e-16。

### 2. 真实 HTTP 进程实测（uvicorn，非仅 TestClient）

以 `/tmp/ctc-venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
启动后：

- `GET /health` → 200：`{"status":"ok","torch":"2.15.0+cpu","device":"cpu",...}`；
- `POST /verify` + `examples/repeat_labels_across_chunks.json` → HTTP 200，
  响应 3585 字节，耗时 ~0.045 s：
  - `loss.chunked_sum = loss.reference_sum = 15.850800310296796`，`abs_diff = 0.0`；
  - `max_abs_weight_grad_error = 7.33e-15`，`max_abs_bias_grad_error = 1.78e-15`；
  - 28/28 个 W 元素、7/7 个 b 元素在 1e-6 内；`comparison.passed = true`；
  - `alignment_state_peak_bytes = 1136`，`recomputed_alignment_frames = 24`
    （T=12，α/β 各重算 12 行），`expanded_target_length U=5`；
- `POST /api/ctc/verify` + 非法样例 → 200，原因与空梯度符合预期；
- `GET /docs` → 200，`/openapi.json` 列出 4 个 POST 路径；
- `examples/send_example.sh` 实跑成功并打印 `passed: True max_abs_error: 7.33e-15`；
- 新增 4 个路由别名经 TestClient 逐一验证均 200 且 passed。
- 实测后已停止该临时 uvicorn 进程，8000 端口释放，避免与 Compose 端口映射冲突。

### 3. 规模/性能与内存边界抽测

| 用例 | T / L / U / V·D / 块数 | 耗时 | 最大误差 | 对齐峰值字节（记账口径） |
|---|---|---|---|---|
| 均衡大块矩阵 | 240 / 48 / 97 / 32·16 / 8 | 0.29 s | 1.8e-12 | 83,728（单张整段 α 表为 186,240） |
| 倾斜分块 200+40 | 240 / 48 / 97 / 32·16 / 2 | 0.16 s | 2.0e-12 | 518,352（随最大块 200 行增长） |
| 长目标 | 260 / 200 / 401 / 31·8 / 4 | 0.25 s | 3.2e-13 | 654,512 |

记账口径：峰值 = 跨块驻留的 K 个边界向量（`K·U·8`）+ 梯度阶段最大块同时驻留的
`A/D/E/g_i` 表字节（含 dtype 字节与行递推临时量），明细见响应
`alignment.memory_breakdown`。结构约束（不拼接整段声学输出、任一时刻仅一块头图）
由代码路径保证并在响应中回传标志。

### 4. Docker 配置核对

- `docker-compose.yml` 已用 PyYAML 解析，服务/端口/健康检查结构正确；
- `Dockerfile` 中 `torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu`
  与本地成功安装并实测的版本/索引一致（pip 可解析）；`requirements.txt` 钉版本均为
  本地实测组合；全部 Python 文件 `py_compile` 通过。

---

## 三、余项与限制（如实说明）

1. **本沙箱没有 Docker CLI / daemon / `/var/run/docker.sock`**（`which docker` 为空、
   无 sudo），因此未能在本机实际执行 `docker compose build/up`。Compose/Dockerfile
   按标准写法编写并做了 YAML/依赖解析核对；应用已在**完全相同的依赖版本**下用
   venv + uvicorn 完成真实 HTTP 实测。交付环境中执行 `docker compose up --build`
   后运行 `./examples/send_example.sh` 即可复核；若构建环境无法访问
   download.pytorch.org / PyPI，需准备对应 wheel 缓存或镜像源。
2. 请求 JSON 模式是依据任务描述设计的规范契约（仓库初始提交为空归档、无平台测试
   脚手架）；已对常见字段命名做别名容错并提供 4 个等价路径。若评测方有既定 schema，
   适配集中在 `app/ctc_chunk.py::normalize_payload` 与 `app/main.py` 路由装饰器。
3. 数值默认 float64；float32 在抽测用例上误差 ~7e-7（满足 1e-6 但余量小于 float64），
   对极大/极长请求如需 float32 建议仍以本接口返回的 `comparison` 为准。
4. `alignment_state_peak_bytes` 是本实现的显式记账值（不同参考实现数值不同），
   可复核公式与明细；它度量对齐 DP 状态而非声学头反传图（后者由“逐块建图/释放”
   结构与 `max_concurrent_acoustic_head_backprop_graphs=1` 保证）。
5. 服务为内网核对工具，未加鉴权/限流；未做高并发压测（FastAPI 同步路由在线程池
   执行，torch 默认 4 线程，可用 `CTC_TORCH_THREADS` 调整）。
6. 按约定未自行创建 git commit；全部交付物位于 `/workspace` 工作树（未跟踪新文件），
   现有分支 `main` 与 `redo/b7610e98-...` 均指向同一个空的初始归档提交。

---

## 四、复现实验命令

```bash
# 自测（不需要 Docker）
/tmp/ctc-venv/bin/python -m app.selfcheck            # 或 ./run_tests.sh
# pytest 入口（需 pip install pytest）
pytest -q tests/test_ctc_verify.py
# 服务 + 样例
uvicorn app.main:app --host 0.0.0.0 --port 8000     # 在 /workspace 下
./examples/send_example.sh
# 交付启动
docker compose up --build
```

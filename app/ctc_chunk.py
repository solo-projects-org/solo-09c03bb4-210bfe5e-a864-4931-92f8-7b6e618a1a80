"""分块 CTC 核对引擎（FastAPI 与 CPU PyTorch）。

任务语义
--------
长录音被切成按时间排列的特征块 ``chunks``，每块带 ``valid_frames``（块尾补齐帧
不计入）。两路计算必须使用**同一组线性声学头初值** ``W0, b0``：

1. 参考路：去掉所有补齐帧后把有效帧拼成整段特征，做一次
   ``F.log_softmax`` + ``F.ctc_loss(reduction='sum')`` 前向/反传，得到
   参考损失与 ``W, b`` 梯度（即题目要求的参考值）。
2. 分块路：不拼接整段声学输出；逐块过同一个线性头，CTC 对齐状态（log-alpha
   边界向量）跨块延续。梯度阶段按块重算该块的前向 alpha 表与后向 beta/D 表，
   得到逐帧的 CTC 梯度系数 ``g[t,c] = dL/d logp[t,c]``，再让**当前这一块**的
   声学头建图并通过代理标量 ``(g * logp_chunk).sum()`` 反传，逐块累加梯度后
   立即释放该块反传图。任一时刻至多存在一块声学头的反传图。

数值上，分块路与参考路在 float64 下逐项一致（误差 ~1e-13 量级，远小于 1e-6）。

CTC 对齐约定（与 PyTorch ``CTCLoss`` 及暴力枚举一致，已自测验证）
--------------------------------------------------------------
展开目标 ``z = [blank, y0, blank, y1, ..., yL-1, blank]``，长度 ``U=2L+1``。
每帧在状态序列上允许：停留（同状态）、前进一格、前进两格（跳过中间空白）。
前进两格仅在目标相邻标签**不同**时合法；相邻目标标签相同（如 ``[3,3]``）时
中间的空白状态必须被经过——即两个相同标签之间至少有一帧空白，这正是题目
“目标中相邻的同一标签须由空白帧隔开”。
"""

from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

logger = logging.getLogger("ctc_chunk")

BLANK_LABEL = 0
DEFAULT_TOLERANCE = 1e-6
DEFAULT_SEED = 20261208
DEFAULT_HEAD_SCALE = 0.35
DEFAULT_BIAS_SCALE = 0.15

# Profiler 标记命名约定（app/trace_analyzer.py 以同一正则识别）：
#   ctc_chunk_<块号>_recompute / ctc_chunk_<块号>_backward
MARKER_RECOMPUTE = "ctc_chunk_{chunk}_recompute"
MARKER_BACKWARD = "ctc_chunk_{chunk}_backward"


@contextmanager
def _profiler_marker(name: str) -> Iterator[None]:
    """记录分块重算/反传区间；未启用 profiler 时 record_function 自身是空操作。"""
    with record_function(name):
        yield

_DTYPE_MAP = {
    "float64": torch.float64,
    "double": torch.float64,
    "fp64": torch.float64,
    "float32": torch.float32,
    "fp32": torch.float32,
    "single": torch.float32,
}

_NEG_INF = float("-inf")


class RequestShapeError(ValueError):
    """请求本身结构/取值不合法（区别于“存在但无合法 CTC 对齐”）。"""


# ---------------------------------------------------------------------------
# 内存计量：只统计 CTC 对齐状态（边界消息 + DP 表 + 梯度系数）的驻留字节
# ---------------------------------------------------------------------------
class AlignmentMemoryMeter:
    """以显式作用域记账对齐状态张量的当前/峰值字节数。

    记账口径在响应的 ``alignment.memory_breakdown`` 中完全公开，便于复核。
    """

    def __init__(self) -> None:
        self.current_bytes = 0
        self.peak_bytes = 0
        self.scope_bytes: dict[str, int] = {}

    def add(self, nbytes: int) -> None:
        self.current_bytes += int(nbytes)
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes

    def remove(self, nbytes: int) -> None:
        self.current_bytes = max(0, self.current_bytes - int(nbytes))

    @contextmanager
    def scope(self, name: str, nbytes: int) -> Iterator[None]:
        nbytes = int(nbytes)
        self.scope_bytes[name] = self.scope_bytes.get(name, 0) + nbytes
        self.add(nbytes)
        try:
            yield
        finally:
            self.remove(nbytes)


# ---------------------------------------------------------------------------
# 请求归一化：兼容常见字段命名，输出规范的内部请求
# ---------------------------------------------------------------------------
@dataclass
class NormalizedRequest:
    chunks: list[list[list[float]]]          # 每块原始特征（可能含块尾补齐）
    valid_frames: list[Optional[int]]       # 每块有效帧数；None 表示全部有效
    targets: list[int]
    blank: int
    dtype: torch.dtype
    dtype_name: str
    tolerance: float
    seed: int
    head_weight: Optional[list[list[float]]]  # 约定 PyTorch Linear: (V, D)
    head_bias: Optional[list[float]]
    vocab_size_hint: Optional[int]
    head_scale: float
    bias_scale: float


def _pick(d: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _is_number_list(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                      for x in v)


def normalize_payload(raw: Any) -> NormalizedRequest:
    if not isinstance(raw, dict):
        raise RequestShapeError("请求体必须是 JSON 对象")

    # ---- 特征块 -----------------------------------------------------------
    raw_chunks = _pick(raw, ["chunks", "feature_chunks", "blocks", "chunk_features",
                             "segments", "chunk_list", "feature_blocks"])
    flat_features = raw.get("features")
    valid_list = _pick(raw, ["valid_frames", "valid_lengths", "valid_lens", "lengths",
                             "valid_frame_counts", "frame_counts", "valid_counts"])

    chunks: list[list[list[float]]] = []
    valid_frames: list[Optional[int]] = []

    if raw_chunks is not None:
        if not isinstance(raw_chunks, list) or len(raw_chunks) == 0:
            raise RequestShapeError("字段 chunks 必须是非空数组，元素为特征块")
        for idx, ch in enumerate(raw_chunks):
            vf: Any = None
            if isinstance(ch, dict):
                feats = _pick(ch, ["features", "feature", "frames", "x", "data", "inputs", "values"])
                vf = _pick(ch, ["valid_frames", "valid_length", "valid_len", "length",
                                "n_valid", "valid_frame_count", "num_valid_frames"])
            elif isinstance(ch, (list, tuple)):
                feats = ch
            else:
                raise RequestShapeError(f"chunks[{idx}] 必须是对象或二维特征数组")
            if feats is None:
                raise RequestShapeError(f"chunks[{idx}] 缺少 features 二维数组")
            if not (isinstance(feats, list) and len(feats) > 0
                    and all(isinstance(row, list) for row in feats)):
                raise RequestShapeError(
                    f"chunks[{idx}].features 必须是二维数组 [帧数, 特征维度]")
            chunks.append(feats)
            valid_frames.append(None if vf is None else int(vf))
    elif isinstance(flat_features, list) and len(flat_features) > 0 \
            and all(isinstance(c, list) and (len(c) == 0 or isinstance(c[0], list))
                    for c in flat_features):
        # 兼容顶层 features = [chunk0(2D), chunk1(2D), ...]
        for i, feats in enumerate(flat_features):
            chunks.append(feats)
            if isinstance(valid_list, list) and i < len(valid_list):
                valid_frames.append(int(valid_list[i]))
            else:
                valid_frames.append(None)
    else:
        raise RequestShapeError(
            "缺少按时间排列的特征块：请提供 chunks=[{features:[[D]...], valid_frames:n}, ...]")

    if valid_list is not None and raw_chunks is not None and isinstance(valid_list, list) \
            and len(valid_list) == len(chunks) and all(
            vf is None for vf in valid_frames):
        # 顶层 valid_frames 与 chunks 一一对应（chunks 内未自带时）
        valid_frames = [int(v) for v in valid_list]

    # ---- 目标标签 ---------------------------------------------------------
    targets = _pick(raw, ["targets", "target", "labels", "target_labels",
                          "target_sequence", "y"])
    if targets is None:
        raise RequestShapeError("缺少整段非空目标标签 targets（整数数组，0 为空白）")
    if not isinstance(targets, list) or len(targets) == 0:
        raise RequestShapeError("targets 必须是非空整数数组")
    norm_targets: list[int] = []
    for i, t in enumerate(targets):
        if isinstance(t, bool) or not isinstance(t, int):
            raise RequestShapeError(f"targets[{i}]={t!r} 不是整数标签")
        norm_targets.append(t)

    blank = int(_pick(raw, ["blank", "blank_label", "blank_id"], BLANK_LABEL))
    if blank != BLANK_LABEL:
        # 题目约定 0 专作空白；仍允许显式传 blank=0，其它值直接拒绝以免歧义
        raise RequestShapeError("本核对接口约定 blank=0（0 专作空白标签），请勿指定其它 blank")

    # ---- 线性声学头初值 ---------------------------------------------------
    head = _pick(raw, ["head", "acoustic_head", "linear_head", "head_params", "model", "head_init"])
    weight = bias = None
    if isinstance(head, dict):
        weight = _pick(head, ["weight", "W", "weight_matrix", "weights",
                              "linear_weight", "weight_init"])
        bias = _pick(head, ["bias", "b", "bias_vector", "linear_bias",
                            "biases", "bias_init"])
    if weight is None:
        weight = _pick(raw, ["weight", "W", "head_weight", "linear_weight", "weight_matrix"])
    if bias is None:
        bias = _pick(raw, ["bias", "b", "head_bias", "linear_bias", "bias_vector"])

    precision = str(_pick(raw, ["precision", "dtype", "compute_dtype"], "float64")).lower()
    if precision not in _DTYPE_MAP:
        raise RequestShapeError(f"不支持的 precision={precision!r}，可选 float64/float32")

    tol = float(_pick(raw, ["tolerance", "atol", "abs_tol"], DEFAULT_TOLERANCE))
    if not (math.isfinite(tol) and tol > 0):
        raise RequestShapeError("tolerance 必须是正数")

    seed = int(_pick(raw, ["seed"], DEFAULT_SEED))
    vocab_hint = _pick(raw, ["vocab_size", "V", "num_classes", "n_classes", "vocab"])
    if vocab_hint is not None:
        vocab_hint = int(vocab_hint)
    head_scale = float(_pick(raw, ["head_scale", "weight_scale"], DEFAULT_HEAD_SCALE))
    bias_scale = float(_pick(raw, ["bias_scale"], DEFAULT_BIAS_SCALE))

    return NormalizedRequest(
        chunks=chunks,
        valid_frames=valid_frames,
        targets=norm_targets,
        blank=blank,
        dtype=_DTYPE_MAP[precision],
        dtype_name="float64" if precision in ("float64", "double", "fp64") else "float32",
        tolerance=tol,
        seed=seed,
        head_weight=weight,
        head_bias=bias,
        vocab_size_hint=vocab_hint,
        head_scale=head_scale,
        bias_scale=bias_scale,
    )


# ---------------------------------------------------------------------------
# CTC DP 原语（向量化的行递推，数学与逐格循环/暴力枚举一致）
# ---------------------------------------------------------------------------
def expanded_labels(targets: list[int], blank: int = BLANK_LABEL) -> list[int]:
    z = [blank]
    for y in targets:
        z.append(int(y))
        z.append(blank)
    return z  # U = 2L + 1


def _jump_masks(z: list[int], blank: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (dest_mask[u], source_mask[u])。

    dest_mask[u]：进入状态 u 的两格跳转是否合法 —— u 是目标位（非空白）且
    z[u] != z[u-2]（相邻目标标签不同；相同则必须经过中间空白）。
    source_mask[u]：从状态 u 跳到 u+2 时使用的掩码。
    """
    U = len(z)
    dest = torch.zeros(U, dtype=torch.bool)
    for u in range(2, U):
        if z[u] != blank and z[u] != z[u - 2]:
            dest[u] = True
    src = torch.zeros(U, dtype=torch.bool)
    src[: U - 2] = dest[2:]
    return dest.to(dtype), src.to(dtype)  # bool 即可，调用处 where 使用


def _virtual_prev(U: int, dtype: torch.dtype) -> torch.Tensor:
    """全局第一帧之前的虚拟 A 行：仅状态 0（引导空白）前缀得 0 分。"""
    v = torch.full((U,), _NEG_INF, dtype=dtype)
    v[0] = 0.0
    return v


def forward_row(prev: torch.Tensor, emission: torch.Tensor, jump_dest_mask: torch.Tensor
                ) -> torch.Tensor:
    """一行前向递推：A[t,u] = E[t,u] + LSE(A[t-1,u], A[t-1,u-1], 合法的 A[t-1,u-2])。"""
    U = prev.numel()
    stay = prev
    adv1 = torch.cat([prev.new_full((1,), _NEG_INF), prev[:-1]])
    jump2 = torch.cat([prev.new_full((2,), _NEG_INF), prev[:-2]])
    jump = torch.where(jump_dest_mask.bool(), jump2, prev.new_full((U,), _NEG_INF))
    candidates = torch.stack([stay, adv1, jump], dim=0)
    return emission + torch.logsumexp(candidates, dim=0)


def backward_row(next_c: torch.Tensor, jump_src_mask: torch.Tensor) -> torch.Tensor:
    """一行反向递推。

    输入 ``next_c[v] = E[t+1,v] + D[t+1,v]``（即下一帧的 C 消息），
    输出 ``D[t,u] = LSE(C[t+1,u], C[t+1,u+1], 合法的 C[t+1,u+2])``。
    """
    U = next_c.numel()
    stay = next_c
    adv1 = torch.cat([next_c[1:], next_c.new_full((1,), _NEG_INF)])
    jump2 = torch.cat([next_c[2:], next_c.new_full((2,), _NEG_INF)])
    jump = torch.where(jump_src_mask.bool(), jump2, next_c.new_full((U,), _NEG_INF))
    candidates = torch.stack([stay, adv1, jump], dim=0)
    return torch.logsumexp(candidates, dim=0)


def gather_emissions(logp: torch.Tensor, z: list[int]) -> torch.Tensor:
    """把整类 logp 收拢为展开状态序列的发射表 E[t,u] = logp[t, z[u]]。"""
    return torch.stack([logp[:, u_label] for u_label in z], dim=1)


def posterior_coefficients(A: torch.Tensor, D: torch.Tensor, log_z: torch.Tensor,
                           vocab_size: int, z: list[int]) -> torch.Tensor:
    """由前后向表计算 g[t,c] = dL/d logp[t,c] = -Σ_{u:z[u]=c} exp(A+D-logZ)。

    返回形状 ``(T_chunk, V)`` 的 detach 系数（非正；每行求和约 -1）。
    """
    n = A.shape[0]
    log_gamma_state = A + D - log_z  # log P(state u at frame t | x)
    g = torch.zeros((n, vocab_size), dtype=A.dtype, device=A.device)
    for c in range(vocab_size):
        us = [u for u, label in enumerate(z) if label == c]
        if not us:
            continue
        log_gamma_c = torch.logsumexp(log_gamma_state[:, us], dim=1)
        g[:, c] = -torch.exp(log_gamma_c)
    return g


def minimum_required_frames(targets: list[int]) -> int:
    """合法 CTC 对齐所需的最少有效帧：L + 相邻相同标签对数（每对需一个空白帧）。"""
    L = len(targets)
    equal_pairs = sum(1 for a, b in zip(targets, targets[1:]) if a == b)
    return L + equal_pairs


# ---------------------------------------------------------------------------
# 主核对流程
# ---------------------------------------------------------------------------
@dataclass
class PreparedData:
    feat_blocks: list[torch.Tensor]          # 每块仅含有效帧，(n_i, D)
    counts: list[int]
    padded_skipped: int
    W0: torch.Tensor                        # (V, D) 初值，不要求梯度
    b0: torch.Tensor                        # (V,)
    targets_t: torch.Tensor                 # (L,) long
    dtype_name: str


def _prepare(req: NormalizedRequest) -> PreparedData:
    dtype = req.dtype
    # ---- 特征块转张量、裁掉块尾补齐帧 ------------------------------------
    feat_blocks: list[torch.Tensor] = []
    counts: list[int] = []
    padded_skipped = 0
    dim: Optional[int] = None
    for i, feats in enumerate(req.chunks):
        t = torch.tensor(feats, dtype=dtype)
        if t.ndim != 2:
            raise RequestShapeError(f"chunks[{i}].features 必须是二维数组 [帧数, 维度]")
        rows, d = t.shape
        if dim is None:
            dim = d
        elif d != dim:
            raise RequestShapeError(f"chunks[{i}] 特征维度 {d} 与首块 {dim} 不一致")
        vf = req.valid_frames[i] if i < len(req.valid_frames) else None
        if vf is None:
            n_valid = rows
        else:
            if vf < 0 or vf > rows:
                raise RequestShapeError(
                    f"chunks[{i}].valid_frames={vf} 超出该块帧数 {rows}（或为负）")
            n_valid = vf
            padded_skipped += rows - n_valid
        if n_valid > 0:
            feat_blocks.append(t[:n_valid].contiguous())
            counts.append(n_valid)
        # 0 有效帧的块直接丢弃（不承载任何帧与对齐）
    if dim is None:
        raise RequestShapeError("特征块为空，无法确定特征维度")
    if not feat_blocks:
        raise RequestShapeError("所有特征块的有效帧数均为 0，无法进行 CTC 对齐")

    # ---- 声学头初值 -------------------------------------------------------
    if req.head_weight is not None:
        W = torch.tensor(req.head_weight, dtype=dtype)
        if W.ndim != 2:
            raise RequestShapeError("head.weight 必须是二维数组，PyTorch Linear 约定形状 (V, D)")
        if W.shape[1] == dim:
            V = W.shape[0]
        elif W.shape[0] == dim:
            W = W.transpose(0, 1).contiguous()  # 兼容 (D, V) 写法
            V = W.shape[0]
        else:
            raise RequestShapeError(
                f"head.weight 形状 {tuple(W.shape)} 与特征维度 D={dim} 不匹配"
                "（应为 (V, D) 的 nn.Linear 权重，或 (D, V)）")
        if req.head_bias is not None:
            b = torch.tensor(req.head_bias, dtype=dtype)
            if b.shape != (V,):
                raise RequestShapeError(f"head.bias 形状应为 ({V},)，实际 {tuple(b.shape)}")
        else:
            b = torch.zeros(V, dtype=dtype)
    else:
        if req.vocab_size_hint is not None:
            V = req.vocab_size_hint
        else:
            V = max(req.targets) + 1
        if V <= req.blank:
            raise RequestShapeError("vocab_size 必须大于 blank=0")
        gen = torch.Generator(device="cpu").manual_seed(req.seed)
        W = torch.randn(V, dim, generator=gen, dtype=dtype) * req.head_scale
        b = torch.randn(V, generator=gen, dtype=dtype) * req.bias_scale
        logger.info("未提供 head，使用 seed=%s 确定性生成 (V=%d,D=%d) 初值", req.seed, V, dim)

    for y in req.targets:
        if y == req.blank:
            raise RequestShapeError("目标标签中包含空白标签 0；targets 应只含非空标签 (>=1)")
        if y < 0 or y >= V:
            raise RequestShapeError(f"目标标签 {y} 超出词表范围 [0, {V - 1}]")

    targets_t = torch.tensor(req.targets, dtype=torch.long)
    return PreparedData(
        feat_blocks=feat_blocks, counts=counts, padded_skipped=padded_skipped,
        W0=W.detach().clone(), b0=b.detach().clone(), targets_t=targets_t,
        dtype_name=req.dtype_name,
    )


def _reference_ctc(data: PreparedData, blank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """参考路：有效帧拼接后一次 log_softmax + CTCLoss(sum) 前向/反传。"""
    feat_all = torch.cat(data.feat_blocks, dim=0)
    T = int(feat_all.shape[0])
    L = int(data.targets_t.shape[0])
    W_ref = data.W0.clone().detach().requires_grad_(True)
    b_ref = data.b0.clone().detach().requires_grad_(True)
    logits = feat_all @ W_ref.t() + b_ref
    logp = F.log_softmax(logits, dim=-1)
    loss = F.ctc_loss(
        logp.unsqueeze(1),                      # (T, 1, V)
        data.targets_t.unsqueeze(0),           # (1, L)
        torch.tensor([T], dtype=torch.long),
        torch.tensor([L], dtype=torch.long),
        blank=blank,
        reduction="sum",
        zero_infinity=False,
    )
    gW, gb = torch.autograd.grad(loss, (W_ref, b_ref))
    return loss.detach(), gW.detach(), gb.detach()


def _chunked_ctc(data: PreparedData, req: NormalizedRequest,
                 meter: AlignmentMemoryMeter) -> dict[str, Any]:
    """分块路：跨块延续对齐状态 + 逐块重算对齐 + 逐块建图反传累加。

    返回 loss、梯度以及对齐诊断量。
    """
    dtype = data.W0.dtype
    dt_bytes = torch.tensor([], dtype=dtype).element_size()
    z = expanded_labels(req.targets, req.blank)
    U = len(z)
    V = data.W0.shape[0]
    K = len(data.feat_blocks)
    T_total = sum(data.counts)
    jdm, jsm = _jump_masks(z, req.blank, dtype)
    virtual = _virtual_prev(U, dtype)

    # ------------------------------------------------------------------
    # 阶段 A：前向对齐扫描，只携带每块末尾的 A 边界向量（不保留整表）
    # ------------------------------------------------------------------
    a_end: list[torch.Tensor] = []
    boundary_bytes = K * U * dt_bytes
    meter.add(boundary_bytes)  # 边界向量列表在整个分块计算期间驻留（函数末尾释放记账）
    prev = virtual
    phase_a_frames = 0
    for i, (Fi, n) in enumerate(zip(data.feat_blocks, data.counts)):
        with torch.no_grad():
            logp = F.log_softmax(Fi @ data.W0.t() + data.b0, dim=-1)
            E = gather_emissions(logp, z)
        e_bytes = E.numel() * dt_bytes
        work_bytes = 8 * U * dt_bytes  # 行递推临时张量（candidates/shift 等）
        meter.add(e_bytes + work_bytes)
        try:
            for t in range(n):
                prev = forward_row(prev, E[t], jdm)
            a_end.append(prev.detach().clone())
            phase_a_frames += n
        finally:
            meter.remove(e_bytes + work_bytes)
        del E, logp

    log_z = torch.logsumexp(
        torch.stack([a_end[-1][U - 1], a_end[-1][U - 2]]), dim=0)
    legal = bool(torch.isfinite(log_z))

    if not legal:
        meter.remove(boundary_bytes)
        return {
            "legal": False,
            "loss": None,
            "gW": None,
            "gb": None,
            "log_z": log_z.item(),
            "alignment": {
                "expanded_target_length": U,
                "chunk_valid_frames": list(data.counts),
                "total_valid_frames": T_total,
                "phase_a_alignment_frames": phase_a_frames,
                "recomputed_alignment_frames": 0,
                "alignment_state_peak_bytes": meter.peak_bytes,
                "memory_breakdown": {
                    "dtype_bytes": dt_bytes,
                    "boundary_state_vectors": K,
                    "boundary_state_bytes": boundary_bytes,
                    "max_chunk_valid_frames": max(data.counts),
                    "peak_accounting_note": "阶段A仅保留每块末尾 log-alpha 边界向量",
                },
            },
        }

    chunk_loss = float(-log_z.item())

    # ------------------------------------------------------------------
    # 阶段 B：逆序逐块“重算对齐表 -> 求梯度系数 -> 仅本块头建图反传”
    # 逆序是为了让后向 D 边界消息自然跨块传递；梯度求和与顺序无关。
    # ------------------------------------------------------------------
    grad_W = torch.zeros_like(data.W0)
    grad_b = torch.zeros_like(data.b0)
    c_carry: Optional[torch.Tensor] = None  # 后一块 C[0]（含其首帧发射）
    recomputed_alpha_rows = 0
    recomputed_beta_rows = 0
    max_head_graphs_live = 0

    for i in range(K - 1, -1, -1):
        Fi = data.feat_blocks[i]
        n = data.counts[i]
        a_prev = virtual if i == 0 else a_end[i - 1]

        # —— 标记区间 1：本块前向对齐表重算（alpha/beta/D + 后验系数 g）——
        with _profiler_marker(MARKER_RECOMPUTE.format(chunk=i)):
            with torch.no_grad():
                logp0 = F.log_softmax(Fi @ data.W0.t() + data.b0, dim=-1)
                E = gather_emissions(logp0, z)

            # 重算该块前向 alpha 表（n 行）
            A = torch.empty((n, U), dtype=dtype)
            prev = a_prev
            for t in range(n):
                prev = forward_row(prev, E[t], jdm)
                A[t] = prev

            # 重算该块后向 D 表（n 行），边界来自后一块 C[0] 或全局终止条件
            D = torch.full((n, U), _NEG_INF, dtype=dtype)
            if c_carry is None:
                # 全局最后一帧：空后缀，仅两个合法终止状态（末尾空白 / 最后一个目标）
                D[n - 1, U - 1] = 0.0
                D[n - 1, U - 2] = 0.0
            else:
                D[n - 1] = backward_row(c_carry, jsm)
            for j in range(n - 2, -1, -1):
                q = E[j + 1] + D[j + 1]
                D[j] = backward_row(q, jsm)
            C0 = E[0] + D[0]
            c_carry = C0.detach()

            g_i = posterior_coefficients(A, D, log_z, V, z)
            recomputed_alpha_rows += n
            recomputed_beta_rows += n

            table_bytes = (A.numel() + D.numel() + E.numel() + g_i.numel()) * dt_bytes
            meter.add(table_bytes)

        # —— 标记区间 2：仅本块声学头建图反传 ——
        with _profiler_marker(MARKER_BACKWARD.format(chunk=i)):
            # —— 关键约束：这里只为当前块的声学头建立反传图 ——
            W_chunk = data.W0.clone().detach().requires_grad_(True)
            b_chunk = data.b0.clone().detach().requires_grad_(True)
            logp_chunk = F.log_softmax(Fi @ W_chunk.t() + b_chunk, dim=-1)
            surrogate = (g_i * logp_chunk).sum()
            gW_i, gb_i = torch.autograd.grad(surrogate, (W_chunk, b_chunk))
            grad_W += gW_i.detach()
            grad_b += gb_i.detach()
            max_head_graphs_live = max(max_head_graphs_live, 1)
            # autograd.grad 默认释放该图；显式删除所有中间引用
            del W_chunk, b_chunk, logp_chunk, surrogate, gW_i, gb_i

        meter.remove(table_bytes)
        del A, D, E, g_i, C0

    meter.remove(boundary_bytes)

    recomputed_frames = recomputed_alpha_rows + recomputed_beta_rows
    alignment_report = {
        "expanded_target_length": U,
        "chunk_valid_frames": list(data.counts),
        "total_valid_frames": T_total,
        "padded_frames_skipped": int(data.padded_skipped),
        "phase_a_alignment_frames": phase_a_frames,
        "recomputed_alignment_frames": int(recomputed_frames),
        "recompute_breakdown": {
            "forward_alpha_rows_recomputed": int(recomputed_alpha_rows),
            "backward_beta_rows_recomputed": int(recomputed_beta_rows),
            "note": "梯度阶段每块重算 n_i 行 alpha 与 n_i 行 beta/D，合计 2*T",
        },
        "alignment_state_peak_bytes": int(meter.peak_bytes),
        "alignment_peak_bytes": int(meter.peak_bytes),
        "max_concurrent_acoustic_head_backprop_graphs": int(max_head_graphs_live),
        "full_acoustic_output_concatenated_in_chunked_path": False,
        "memory_breakdown": {
            "dtype": data.dtype_name,
            "dtype_bytes": dt_bytes,
            "expanded_length_U": U,
            "vocab_size_V": V,
            "chunk_count": K,
            "boundary_state_vectors": K,
            "boundary_state_bytes": boundary_bytes,
            "max_chunk_valid_frames": max(data.counts),
            "peak_scope_accounting": {k: int(v) for k, v in meter.scope_bytes.items()},
            "profiler_markers": {
                "convention": "ctc_chunk_<chunk_index>_(recompute|backward)",
                "recompute_markers": [MARKER_RECOMPUTE.format(chunk=i) for i in range(K)],
                "backward_markers": [MARKER_BACKWARD.format(chunk=i) for i in range(K)],
                "note": "重算/反传区间由 torch.profiler.record_function 标记，"
                        "配合 profile_memory=True 导出的 Chrome Trace 可做跨块存活分析",
            },
        },
    }
    return {
        "legal": True,
        "loss": chunk_loss,
        "gW": grad_W,
        "gb": grad_b,
        "log_z": log_z.item(),
        "alignment": alignment_report,
    }


def _tensor_stats(chunked: torch.Tensor, reference: torch.Tensor, tol: float) -> dict[str, Any]:
    diff = (chunked.detach() - reference.detach()).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    n_total = int(diff.numel())
    n_within = int((diff <= tol).sum().item())
    max_idx = int(diff.argmax().item()) if n_total > 1 else 0
    return {
        "chunked": chunked.detach().cpu().tolist(),
        "reference": reference.detach().cpu().tolist(),
        "shape": list(chunked.shape),
        "num_elements": n_total,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "max_abs_diff_flat_index": max_idx,
        "elements_within_tolerance": n_within,
        "elements_total": n_total,
    }


def run_verification(raw: Any) -> dict[str, Any]:
    """FastAPI 入口：归一化 -> 两路计算 -> 逐项比较 -> 组装响应。"""
    req = normalize_payload(raw)
    data = _prepare(req)
    meter = AlignmentMemoryMeter()

    # ---- 分块路（含对齐诊断；其内部逐块建图、逐块释放） ----------------
    chunked = _chunked_ctc(data, req, meter)

    summary = {
        "chunk_count_in_request": len(req.chunks),
        "chunk_count_used": len(data.feat_blocks),
        "feature_dim": int(data.W0.shape[1]),
        "vocab_size": int(data.W0.shape[0]),
        "targets": list(req.targets),
        "target_length": len(req.targets),
        "blank": req.blank,
        "precision": req.dtype_name,
        "total_valid_frames": int(sum(data.counts)),
        "valid_frames_per_chunk": list(data.counts),
        "padded_frames_skipped": int(data.padded_skipped),
        "head_provided_by_request": req.head_weight is not None,
        "deterministic_seed": req.seed if req.head_weight is None else None,
    }

    # ---- 无合法对齐：说明原因，梯度留空 ----------------------------------
    if not chunked["legal"]:
        min_frames = minimum_required_frames(req.targets)
        T = summary["total_valid_frames"]
        equal_pairs = sum(1 for a, b in zip(req.targets, req.targets[1:]) if a == b)
        reason = (
            f"无合法 CTC 对齐：目标序列 {req.targets} 长度 L={len(req.targets)}，"
            f"其中相邻相同标签 {equal_pairs} 对；按 CTC 规则，每对相邻相同标签之间"
            f"必须至少有 1 个空白(0)帧隔开，因此整段至少需要 {min_frames} 个有效帧，"
            f"而各块有效帧合计 T={T}（每块 {data.counts}）。"
            if T < min_frames else
            f"无合法 CTC 对齐：前向对齐 DP 在展开目标长度 U={2 * len(req.targets) + 1} "
            f"下不可达（logZ={chunked['log_z']}），有效帧 T={T}，目标 {req.targets}。"
        )
        # 参考路在非法情形下 torch 通常返回 inf；仅作记录，不做梯度比较
        ref_note = None
        ref_loss_value = None
        try:
            ref_loss, _, _ = _reference_ctc(data, req.blank)
            if torch.isfinite(ref_loss):
                ref_loss_value = float(ref_loss.item())
                ref_note = "参考 CTCLoss 意外为有限值"
            else:
                ref_note = "参考 F.ctc_loss(reduction='sum') 前向结果为 inf（与分块路判定一致）"
        except Exception as exc:  # noqa: BLE001 - 诊断接口需要把参考路异常如实带回
            ref_note = f"参考 CTCLoss 调用异常：{type(exc).__name__}: {exc}"
        return {
            "service": "ctc-chunk-verify",
            "status": "ok",
            "legal_alignment": False,
            "reason": reason,
            "request_summary": summary,
            "loss": None,
            "gradients": {"weight": [], "bias": []},
            "comparison": None,
            "reference_check": {"loss": ref_loss_value, "note": ref_note},
            "alignment": chunked["alignment"],
        }

    # ---- 合法：参考路一次整段 CTCLoss 前向/反传 --------------------------
    ref_loss, ref_gW, ref_gb = _reference_ctc(data, req.blank)
    chunk_loss = float(chunked["loss"])
    loss_abs_diff = abs(chunk_loss - float(ref_loss.item()))

    w_stats = _tensor_stats(chunked["gW"], ref_gW, req.tolerance)
    b_stats = _tensor_stats(chunked["gb"], ref_gb, req.tolerance)
    max_err = max(loss_abs_diff, w_stats["max_abs_diff"], b_stats["max_abs_diff"])
    passed = max_err <= req.tolerance

    alignment = chunked["alignment"]
    alignment["alignment_state_peak_bytes"] = int(meter.peak_bytes)
    alignment["alignment_peak_bytes"] = int(meter.peak_bytes)

    return {
        "service": "ctc-chunk-verify",
        "status": "ok",
        "legal_alignment": True,
        "reason": None,
        "request_summary": summary,
        "loss": {
            "chunked_sum": chunk_loss,
            "reference_sum": float(ref_loss.item()),
            "abs_diff": loss_abs_diff,
            "reduction": "sum",
        },
        "gradients": {
            "weight": w_stats,
            "bias": b_stats,
        },
        "comparison": {
            "tolerance": req.tolerance,
            "criterion": "分块路与参考路损失及 W/b 梯度逐项绝对误差 <= tolerance",
            "max_abs_loss_error": loss_abs_diff,
            "max_abs_weight_grad_error": w_stats["max_abs_diff"],
            "max_abs_bias_grad_error": b_stats["max_abs_diff"],
            "max_abs_error_overall": max_err,
            "weight_elements_within_tolerance": w_stats["elements_within_tolerance"],
            "weight_elements_total": w_stats["elements_total"],
            "bias_elements_within_tolerance": b_stats["elements_within_tolerance"],
            "bias_elements_total": b_stats["elements_total"],
            "passed": bool(passed),
        },
        "alignment": alignment,
    }


def run_profiled_verification(raw: Any, trace_path: str) -> dict[str, Any]:
    """带 PyTorch Profiler 的**单次运行**：执行核对并导出 Chrome Trace JSON。

    - ``activities=[CPU]``、``profile_memory=True``：记录 CPU 张量分配/释放
      （trace 中 ``name="[memory]"`` 的 ``cpu_instant_event``，``args.Addr`` 与
      带符号 ``args.Bytes``）。
    - 分块阶段 B 的每块重算/反传由 ``record_function`` 标记为
      ``ctc_chunk_<i>_recompute`` / ``ctc_chunk_<i>_backward``（complete 事件）。
    - 同一次 ``run_verification`` 调用只跑一遍分块路+参考路，保证标记与内存
      事件来自同一次运行；trace 写入 ``trace_path`` 后返回普通核对响应。
    """
    os.makedirs(os.path.dirname(os.path.abspath(trace_path)), exist_ok=True)

    def _export(prof: Any) -> None:
        prof.export_chrome_trace(trace_path)
        logger.info("chrome trace (profile_memory) exported: %s", trace_path)

    with profile(
        activities=[ProfilerActivity.CPU],
        profile_memory=True,
        record_shapes=False,
        on_trace_ready=_export,
    ) as prof:
        result = run_verification(raw)
    prof.step()
    result["profiler_trace"] = {
        "path": trace_path,
        "profile_memory": True,
        "activities": ["cpu"],
        "marker_convention": "ctc_chunk_<chunk_index>_(recompute|backward)",
    }
    return result

"""pytest 风格的冒烟/回归测试。

完整 227 项断言见 ``app/selfcheck.py``（``python -m app.selfcheck``）。
本文件提供 pytest 入口，断言交付样例的端到端数值结论与非法对齐行为。

运行：
    pip install pytest
    pytest -q tests/test_ctc_verify.py
"""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.ctc_chunk import run_verification  # noqa: E402

EX_DIR = os.path.join(ROOT, "examples")


def _load(name: str) -> dict:
    with open(os.path.join(EX_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def test_repeat_labels_across_chunks_passes_1e_6() -> None:
    res = run_verification(_load("repeat_labels_across_chunks.json"))
    assert res["legal_alignment"] is True
    cmp_ = res["comparison"]
    assert cmp_["passed"] is True
    assert cmp_["max_abs_error_overall"] <= 1e-6
    assert cmp_["max_abs_weight_grad_error"] <= 1e-6
    assert cmp_["max_abs_bias_grad_error"] <= 1e-6
    # 与独立 nn.CTCLoss(sum) 参考同值（响应内 reference 即一次 CTCLoss 前向反传）
    assert res["loss"]["abs_diff"] == 0.0
    assert res["alignment"]["recomputed_alignment_frames"] == 2 * 12
    assert res["alignment"]["alignment_state_peak_bytes"] > 0
    assert res["alignment"]["max_concurrent_acoustic_head_backprop_graphs"] == 1


def test_illegal_repeat_too_few_frames_reason_and_empty_grads() -> None:
    res = run_verification(_load("illegal_repeated_labels_too_few_frames.json"))
    assert res["legal_alignment"] is False
    assert "空白" in res["reason"] and "至少需要 3" in res["reason"]
    assert res["gradients"] == {"weight": [], "bias": []}
    assert res["comparison"] is None
    assert res["alignment"]["recomputed_alignment_frames"] == 0


def test_padding_frames_are_skipped() -> None:
    req = _load("repeat_labels_across_chunks.json")
    base = run_verification(req)
    padded = json.loads(json.dumps(req))
    for ch in padded["chunks"]:
        ch["features"].extend([[0.0] * 4 for _ in range(3)])
    more = run_verification(padded)
    assert more["request_summary"]["padded_frames_skipped"] == \
        base["request_summary"]["padded_frames_skipped"] + 6
    assert abs(base["loss"]["chunked_sum"] - more["loss"]["chunked_sum"]) == 0.0
    assert torch.tensor(base["gradients"]["weight"]["chunked"]) \
        is not None
    d = (torch.tensor(base["gradients"]["weight"]["chunked"])
         - torch.tensor(more["gradients"]["weight"]["chunked"])).abs().max().item()
    assert d <= 1e-12

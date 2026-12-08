#!/usr/bin/env python3
"""生成交付用 API 请求样例（确定性，可重复运行）。

主样例 examples/repeat_labels_across_chunks.json：
  - 目标 [3, 3]：相邻重复标签，CTC 要求两个 3 之间至少一帧空白；
  - 两个按时间排列的特征块，重复标签的对齐跨越块边界（边界处对齐状态延续）；
  - 每块都带块尾补齐帧（valid_frames < features 行数），核对时必须跳过。

另生成一个无合法对齐样例 examples/illegal_repeated_labels_too_few_frames.json。

用法（在 /workspace 下）：
    python scripts/make_example.py
"""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX_DIR = os.path.join(ROOT, "examples")


def _head(V: int, D: int, seed: int, w_scale: float = 0.35, b_scale: float = 0.15):
    g = torch.Generator(device="cpu").manual_seed(seed)
    W = (torch.randn(V, D, generator=g, dtype=torch.float64) * w_scale)
    b = (torch.randn(V, generator=g, dtype=torch.float64) * b_scale)
    return W, b


def _chunk(rows: int, valid: int, D: int, seed: int) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    feats = torch.randn(rows, D, generator=g, dtype=torch.float64)
    # 块尾补齐帧置零（实际接口按 valid_frames 跳过，取值不影响结果）
    if valid < rows:
        feats[valid:] = 0.0
    return {"name": f"chunk-{seed}", "features": feats.tolist(), "valid_frames": valid}


def main() -> None:
    os.makedirs(EX_DIR, exist_ok=True)

    # ---- 主样例：重复标签 [3,3] 跨两个块，含补齐 -------------------------
    D, V = 4, 7
    W, b = _head(V, D, seed=20261208)
    main_req = {
        "description": (
            "重复标签跨块核对样例：targets=[3,3]（相邻相同标签，中间必须有空白帧）；"
            "两个时间块各含块尾补齐（8 行/有效 6 帧，7 行/有效 6 帧），"
            "总有效帧 T=12，CTC 对齐跨块延续。head 为两路共用的同一组线性声学头初值"
            "（PyTorch nn.Linear 约定 weight 形状 [V,D]）。"
        ),
        "blank": 0,
        "precision": "float64",
        "tolerance": 1e-6,
        "targets": [3, 3],
        "head": {"weight": W.tolist(), "bias": b.tolist()},
        "chunks": [
            _chunk(rows=8, valid=6, D=D, seed=101),
            _chunk(rows=7, valid=6, D=D, seed=202),
        ],
    }
    # 修正块名
    main_req["chunks"][0]["name"] = "chunk-0 (8 rows, 6 valid, 2 tail-padding)"
    main_req["chunks"][1]["name"] = "chunk-1 (7 rows, 6 valid, 1 tail-padding)"
    path = os.path.join(EX_DIR, "repeat_labels_across_chunks.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(main_req, f, ensure_ascii=False, indent=2)
    print("wrote", path, f"({os.path.getsize(path)} bytes)")

    # ---- 非法对齐样例：[5,5] 最少 3 帧，却只有 2 个有效帧 ---------------
    D2, V2 = 3, 8
    W2, b2 = _head(V2, D2, seed=77, w_scale=0.3)
    illegal_req = {
        "description": (
            "无合法对齐样例：targets=[5,5] 需要 L+equal_pairs=3 个有效帧"
            "（5,blank,5），但两个块各只有 1 个有效帧（各带 1 个补齐行），T=2。"
            "接口应返回 legal_alignment=false、原因说明且梯度为空。"
        ),
        "blank": 0,
        "precision": "float64",
        "targets": [5, 5],
        "head": {"weight": W2.tolist(), "bias": b2.tolist()},
        "chunks": [
            {"name": "chunk-0 (2 rows, 1 valid)",
             "features": _chunk(2, 1, D2, seed=303)["features"], "valid_frames": 1},
            {"name": "chunk-1 (2 rows, 1 valid)",
             "features": _chunk(2, 1, D2, seed=404)["features"], "valid_frames": 1},
        ],
    }
    path2 = os.path.join(EX_DIR, "illegal_repeated_labels_too_few_frames.json")
    with open(path2, "w", encoding="utf-8") as f:
        json.dump(illegal_req, f, ensure_ascii=False, indent=2)
    print("wrote", path2, f"({os.path.getsize(path2)} bytes)")


if __name__ == "__main__":
    sys.exit(main())

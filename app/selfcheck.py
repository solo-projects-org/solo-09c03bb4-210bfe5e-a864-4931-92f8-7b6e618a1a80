#!/usr/bin/env python3
"""交付前自测：分块 CTC 核对引擎 + FastAPI 接口。

运行（在 /workspace 下，使用项目 venv）：
    /tmp/ctc-venv/bin/python -m app.selfcheck            # 全部断言
    /tmp/ctc-venv/bin/python -m app.selfcheck --write-expected
                                                         # 刷新 examples/expected_response.json

覆盖：
  1. 固定样例 + 随机矩阵（重复标签跨块、多块、最小帧数、块尾补齐）；
  2. 与独立的 nn.Linear + nn.CTCLoss(reduction='sum') 端到端反传参考逐项比较；
  3. 补齐帧跳过的不变性；字段别名 / (D,V) 权重约定；float32；
  4. 无合法对齐：原因 + 空梯度 + 诊断量；
  5. FastAPI TestClient：/health、/verify、非法请求、坏请求。
"""
from __future__ import annotations

import json
import os
import sys
import copy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.ctc_chunk import run_verification, minimum_required_frames

EX_DIR = os.path.join(ROOT, "examples")
FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(f"{name}: {detail}")


# ---------------------------------------------------------------------------
# 独立评分参考：完全按题目描述的 grader 写法（nn.Linear + 一次 CTCLoss sum）
# ---------------------------------------------------------------------------
def grader_reference(payload: dict, dtype=torch.float64):
    req_chunks = payload["chunks"]
    vfs = payload.get("valid_frames")
    xs = []
    for i, ch in enumerate(req_chunks):
        arr = torch.tensor(ch["features"] if isinstance(ch, dict) else ch, dtype=dtype)
        n = ch.get("valid_frames") if isinstance(ch, dict) else None
        if n is None and vfs is not None:
            n = vfs[i]
        n = arr.shape[0] if n is None else int(n)
        xs.append(arr[:n])
    x = torch.cat(xs, dim=0)
    D = x.shape[1]
    W = torch.tensor(payload["head"]["weight"], dtype=dtype)
    b = torch.tensor(payload["head"]["bias"], dtype=dtype)
    V = W.shape[0] if W.shape[1] == D else W.shape[1]
    head = nn.Linear(D, V, bias=True).to(dtype)
    with torch.no_grad():
        if W.shape == (V, D):
            head.weight.copy_(W)
            head.bias.copy_(b)
        else:  # (D, V)
            head.weight.copy_(W.t().contiguous())
            head.bias.copy_(b)
    ctc = nn.CTCLoss(blank=int(payload.get("blank", 0)), reduction="sum", zero_infinity=False)
    targets = torch.tensor(payload["targets"], dtype=torch.long)
    T = int(x.shape[0])
    L = int(targets.shape[0])
    logp = F.log_softmax(head(x), dim=-1)
    loss = ctc(logp.unsqueeze(1), targets.unsqueeze(0),
               torch.tensor([T], dtype=torch.long), torch.tensor([L], dtype=torch.long))
    loss.backward()
    return float(loss.item()), head.weight.grad.detach().clone(), head.bias.grad.detach().clone()


def make_payload(seed: int, targets: list[int], counts: list[int], pads: list[int],
                 D: int = 4, V: int = 7, dtype=torch.float64) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_scale = 0.4 if dtype == torch.float64 else 0.5
    W = torch.randn(V, D, generator=g, dtype=dtype) * w_scale
    b = torch.randn(V, generator=g, dtype=dtype) * 0.1
    chunks = []
    for ci, (n, pad) in enumerate(zip(counts, pads)):
        rows = n + pad
        f = torch.randn(rows, D, generator=g, dtype=dtype)
        if pad:
            f[n:] = 0.0
        chunks.append({"name": f"c{ci}", "features": f.tolist(), "valid_frames": n})
    return {
        "blank": 0,
        "precision": "float64" if dtype == torch.float64 else "float32",
        "tolerance": 1e-6,
        "targets": targets,
        "head": {"weight": W.tolist(), "bias": b.tolist()},
        "chunks": chunks,
    }


def assert_response_matches_grader(name: str, payload: dict, tol: float = 1e-6) -> dict:
    res = run_verification(copy.deepcopy(payload))
    if not res["legal_alignment"]:
        check(name + " legal", False, res.get("reason", ""))
        return res
    check(name + " legal", True)
    c = res["comparison"]
    check(name + " chunked-vs-reference passed<=1e-6", c["passed"],
          f"max_err={c['max_abs_error_overall']:.3e}")
    check(name + " loss abs<=1e-6", c["max_abs_loss_error"] <= tol,
          f"{c['max_abs_loss_error']:.3e}")
    check(name + " dW abs<=1e-6", c["max_abs_weight_grad_error"] <= tol,
          f"{c['max_abs_weight_grad_error']:.3e}")
    check(name + " db abs<=1e-6", c["max_abs_bias_grad_error"] <= tol,
          f"{c['max_abs_bias_grad_error']:.3e}")

    # 独立 grader 参考（nn 模块写法）
    gl, gW, gb = grader_reference(payload)
    cW = torch.tensor(res["gradients"]["weight"]["chunked"], dtype=gW.dtype)
    cb = torch.tensor(res["gradients"]["bias"]["chunked"], dtype=gb.dtype)
    dW = (cW - gW).abs().max().item()
    db = (cb - gb).abs().max().item()
    dL = abs(res["loss"]["chunked_sum"] - gl)
    check(name + " vs nn.CTCLoss grader loss", dL <= tol, f"dL={dL:.3e} ref={gl:.6f}")
    check(name + " vs nn.CTCLoss grader dW", dW <= tol, f"max|dW|={dW:.3e}")
    check(name + " vs nn.CTCLoss grader db", db <= tol, f"max|db|={db:.3e}")

    # 诊断量真实性
    al = res["alignment"]
    check(name + " peak_bytes>0", isinstance(al["alignment_state_peak_bytes"], int)
          and al["alignment_state_peak_bytes"] > 0, str(al["alignment_state_peak_bytes"]))
    T = sum(payload["chunks"][i]["valid_frames"] for i in range(len(payload["chunks"])))
    check(name + " recomputed_frames==2T", al["recomputed_alignment_frames"] == 2 * T,
          f"{al['recomputed_alignment_frames']} vs {2*T}")
    check(name + " single graph invariant flag",
          al["max_concurrent_acoustic_head_backprop_graphs"] == 1
          and al["full_acoustic_output_concatenated_in_chunked_path"] is False)
    return res


def main() -> int:
    write_expected = "--write-expected" in sys.argv
    torch.set_num_threads(4)

    # 1) 交付的主样例文件 ---------------------------------------------------
    example_path = os.path.join(EX_DIR, "repeat_labels_across_chunks.json")
    example = json.load(open(example_path, encoding="utf-8"))
    res_ex = assert_response_matches_grader("example/repeat_labels_across_chunks", example)
    if write_expected:
        out = os.path.join(EX_DIR, "expected_response.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res_ex, f, ensure_ascii=False, indent=2)
        print("wrote", out)

    # 2) 随机/边界矩阵 ------------------------------------------------------
    cases = [
        ("minimal-single-label-T1", [1], [1], [0], 4, 4),
        ("distinct-pair-T2-single-chunk", [1, 2], [2], [0], 4, 6),
        ("repeat-pair-min-T3-split-1+2", [2, 2], [1, 2], [1, 0], 4, 6),
        ("repeat-pair-cross-boundary", [3, 3], [4, 4], [2, 1], 4, 7),
        ("double-repeat-[1,1,2,2]-min6", [1, 1, 2, 2], [3, 3], [0, 2], 5, 8),
        ("triple-repeat-min5-split-3+2", [7, 7, 7], [3, 2], [0, 1], 4, 9),
        ("aba-three-chunks", [1, 2, 1], [2, 3, 2], [1, 0, 0], 4, 6),
        ("repeat-straddle-3-chunks", [4, 4, 5, 5], [3, 3, 3], [0, 2, 0], 6, 9),
        ("longish-random-1", [2, 3, 3, 4, 2, 5], [5, 4, 6], [2, 0, 1], 5, 8),
        ("longish-random-2", [1, 2, 3, 2, 1], [4, 4, 4, 4], [1, 1, 1, 1], 8, 10),
    ]
    for ci, (name, targets, counts, pads, D, V) in enumerate(cases):
        payload = make_payload(1000 + ci, targets, counts, pads, D=D, V=V)
        assert_response_matches_grader(name, payload)

    # 更多 seeded 随机用例（保证 T >= 最小帧数）
    g = torch.Generator().manual_seed(424242)
    for ci in range(8):
        L = int(torch.randint(1, 7, (1,), generator=g).item())
        V = int(torch.randint(max(L, 3) + 2, 12, (1,), generator=g).item())
        targets = [int(torch.randint(1, V, (1,), generator=g).item()) for _ in range(L)]
        K = int(torch.randint(1, 4, (1,), generator=g).item())
        min_t = minimum_required_frames(targets)
        base = max(4, min_t // K + 1)
        counts = [base] * K
        # 随机把额外帧分配到各块
        extra = int(torch.randint(0, 6, (1,), generator=g).item())
        for _ in range(extra):
            counts[int(torch.randint(0, K, (1,), generator=g).item())] += 1
        pads = [int(torch.randint(0, 3, (1,), generator=g).item()) for _ in range(K)]
        payload = make_payload(5000 + ci, targets, counts, pads, D=int(torch.randint(3, 9, (1,), generator=g).item()), V=V)
        assert_response_matches_grader(f"random-{ci} tgt={targets}", payload)

    # 3) 补齐帧不变性：同样有效数据，多加补齐行，结果必须一致 ---------------
    base_payload = make_payload(909, [3, 3], [5, 5], [0, 0], D=4, V=7)
    r_base = run_verification(copy.deepcopy(base_payload))
    padded_payload = copy.deepcopy(base_payload)
    for ch in padded_payload["chunks"]:
        extra_rows = [[0.0] * 4 for _ in range(3)]
        ch["features"] = ch["features"] + extra_rows
    r_pad = run_verification(padded_payload)
    dL = abs(r_base["loss"]["chunked_sum"] - r_pad["loss"]["chunked_sum"])
    dW = (torch.tensor(r_base["gradients"]["weight"]["chunked"])
          - torch.tensor(r_pad["gradients"]["weight"]["chunked"])).abs().max().item()
    check("padding-invariance loss", dL <= 1e-12, f"dL={dL:.3e}")
    check("padding-invariance dW", dW <= 1e-12, f"dW={dW:.3e}")
    check("padding-invariance skipped count",
          r_pad["request_summary"]["padded_frames_skipped"] == 6,
          str(r_pad["request_summary"]["padded_frames_skipped"]))

    # 4) 字段别名 + (D,V) 权重约定 + 顶层 valid_frames ----------------------
    alias_payload = {
        "target_labels": [2, 2],
        "blank_label": 0,
        "precision": "float64",
        "valid_frames": [3],
        "W": torch.randn(4, 6, generator=torch.Generator().manual_seed(5), dtype=torch.float64).mul_(0.3).tolist(),
        "b": torch.randn(6, generator=torch.Generator().manual_seed(6), dtype=torch.float64).tolist(),
        "feature_chunks": [torch.randn(3, 4, generator=torch.Generator().manual_seed(7),
                                       dtype=torch.float64).tolist()],
    }
    r_alias = run_verification(alias_payload)
    check("alias/(D,V) convention legal+passed",
          r_alias["legal_alignment"] and r_alias["comparison"]["passed"],
          f"err={r_alias['comparison']['max_abs_error_overall'] if r_alias['legal_alignment'] else r_alias['reason']}")

    # 5) float32 路径（记录精度；交付默认 float64 保证 1e-6） ----------------
    f32 = make_payload(31337, [2, 2, 1], [4, 3], [1, 1], D=4, V=7, dtype=torch.float32)
    r32 = run_verification(f32)
    e32 = r32["comparison"]["max_abs_error_overall"] if r32["legal_alignment"] else float("inf")
    check("float32 chunked-vs-reference within 1e-5", e32 <= 1e-5, f"max_err={e32:.3e}")
    print(f"    (float32 实测最大误差 {e32:.3e}；接口默认 float64 以满足 1e-6)")

    # 6) 无合法对齐（引擎层） ----------------------------------------------
    illegal_path = os.path.join(EX_DIR, "illegal_repeated_labels_too_few_frames.json")
    illegal = json.load(open(illegal_path, encoding="utf-8"))
    r_il = run_verification(illegal)
    check("illegal example legal=false", r_il["legal_alignment"] is False)
    check("illegal reason explains blank separation",
          isinstance(r_il["reason"], str) and "空白" in r_il["reason"] and "3" in r_il["reason"],
          r_il["reason"])
    check("illegal gradients empty", r_il["gradients"] == {"weight": [], "bias": []})
    check("illegal recomputed frames 0", r_il["alignment"]["recomputed_alignment_frames"] == 0)
    check("illegal peak bytes reported", r_il["alignment"]["alignment_state_peak_bytes"] > 0)
    check("illegal reference inf noted", "inf" in (r_il["reference_check"]["note"] or ""),
          str(r_il["reference_check"]))

    # 完全不可达的其它情形：T=1 目标 [1,1,1]（最少 3 帧）
    r_il2 = run_verification(make_payload(1, [1, 1, 1], [1], [0], D=3, V=5))
    check("triple-repeat T=1 illegal", not r_il2["legal_alignment"]
          and "至少需要 5" in r_il2["reason"], r_il2["reason"])

    # 7) FastAPI HTTP 层（TestClient） --------------------------------------
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    h = client.get("/health")
    check("GET /health 200", h.status_code == 200 and h.json()["status"] == "ok", h.text[:200])

    p = client.post("/verify", content=json.dumps(example),
                    headers={"Content-Type": "application/json"})
    check("POST /verify example 200", p.status_code == 200, p.text[:300])
    body = p.json()
    check("HTTP example passed", body.get("comparison", {}).get("passed") is True,
          str(body.get("comparison")))

    p2 = client.post("/api/ctc/verify", json=illegal)
    check("POST /api/ctc/verify illegal 200+legal=false",
          p2.status_code == 200 and p2.json()["legal_alignment"] is False, p2.text[:200])

    bad = {"targets": [0, 1], "chunks": [{"features": [[0.1, 0.2]], "valid_frames": 1}],
           "head": {"weight": [[0.1, 0.2], [0.3, 0.4]], "bias": [0.0, 0.0]}}
    p3 = client.post("/verify", json=bad)
    check("target contains blank 0 -> 400", p3.status_code == 400, f"{p3.status_code} {p3.text[:200]}")

    p4 = client.post("/verify", json={"chunks": []})
    check("empty chunks -> 400", p4.status_code == 400, f"{p4.status_code}")

    # 8) 流式 Chrome Trace 内存分析（真实 profiler 轨迹 + HTTP 端点） --------
    import tempfile
    from app.ctc_chunk import run_profiled_verification
    from app.trace_analyzer import TraceAnalyzer, TraceFormatError, MAX_EVENTS

    trace_path = os.path.join(tempfile.mkdtemp(prefix="selfcheck-"), "trace.json")
    prof_res = run_profiled_verification(copy.deepcopy(example), trace_path)
    check("profiled verification passed",
          prof_res["legal_alignment"] and prof_res["comparison"]["passed"],
          str(prof_res.get("comparison")))
    trace_bytes = open(trace_path, "rb").read()

    # 整文件分析
    with tempfile.TemporaryDirectory() as td:
        whole = TraceAnalyzer(tmp_dir=td)
        whole.feed_bytes(trace_bytes)
        rep = whole.finish()
    check("real trace has 2 chunks in order", rep["processing_order"] == [1, 0],
          str(rep["processing_order"]))
    check("real trace both phases marked",
          {m for v in rep["markers"].values() for m in v["phases"]}
          == {"recompute", "backward"})
    r_first = rep["chunk_reports"][0]
    check("real trace chunk report boundary",
          r_first["chunk"] == 1 and r_first["next_chunk"] == 0
          and r_first["allocations_in_chunk"] > 0
          and 0 <= r_first["surviving_allocations"]
          <= r_first["allocations_in_chunk"])
    check("real trace unmatched free handling",
          rep["matching"]["unmatched_frees_skipped"] >= 0)
    check("real trace bounded resources reported",
          rep["bounded_resources"]["max_events_cap"] == MAX_EVENTS
          and rep["bounded_resources"]["spill_run_files"] == 0
          and rep["event_counts"]["memory_events"] > 0)

    # 任意字节切分结果一致（含 1 字节）
    with tempfile.TemporaryDirectory() as td:
        an = TraceAnalyzer(tmp_dir=td)
        for i in range(0, len(trace_bytes), 37):
            an.feed_bytes(trace_bytes[i:i + 37])
        rep_split = an.finish()
    check("byte-split analysis identical",
          rep_split["chunk_reports"] == rep["chunk_reports"]
          and rep_split["last_chunk_report_at_trace_end"]
          == rep["last_chunk_report_at_trace_end"])

    # 同址释放后复用：构造确定性轨迹
    reuse_events = [
        {"ph": "X", "name": "ctc_chunk_1_recompute", "ts": 1000, "dur": 300,
         "pid": 1, "tid": 1, "args": {}},
        {"ph": "i", "name": "[memory]", "ts": 1050, "pid": 1, "tid": 1,
         "args": {"Bytes": 1000, "Addr": 0xA000, "Device Type": 0}},
        {"ph": "i", "name": "[memory]", "ts": 1100, "pid": 1, "tid": 1,
         "args": {"Bytes": -1000, "Addr": 0xA000, "Device Type": 0}},
        {"ph": "i", "name": "[memory]", "ts": 1150, "pid": 1, "tid": 1,
         "args": {"Bytes": 600, "Addr": 0xA000, "Device Type": 0}},
        {"ph": "i", "name": "[memory]", "ts": 1200, "pid": 1, "tid": 1,
         "args": {"Bytes": 400, "Addr": 0xB000, "Device Type": 0}},
        {"ph": "X", "name": "ctc_chunk_1_backward", "ts": 1300, "dur": 200,
         "pid": 1, "tid": 1, "args": {}},
        {"ph": "X", "name": "ctc_chunk_0_recompute", "ts": 2000, "dur": 300,
         "pid": 1, "tid": 1, "args": {}},
        {"ph": "i", "name": "[memory]", "ts": 2000, "pid": 1, "tid": 1,
         "args": {"Bytes": -400, "Addr": 0xB000, "Device Type": 0}},
        {"ph": "X", "name": "ctc_chunk_0_backward", "ts": 2300, "dur": 200,
         "pid": 1, "tid": 1, "args": {}},
    ]
    reuse_bytes = json.dumps({"traceEvents": reuse_events}).encode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        rr = TraceAnalyzer(tmp_dir=td)
        for i in range(0, len(reuse_bytes), 5):
            rr.feed_bytes(reuse_bytes[i:i + 5])
        reuse_rep = rr.finish()
    cr = reuse_rep["chunk_reports"][0]
    check("address reuse survival",
          cr["allocations_in_chunk"] == 3 and cr["allocated_bytes_in_chunk"] == 2000
          and cr["surviving_allocations"] == 1 and cr["surviving_bytes"] == 600
          and cr["freed_at_or_before_boundary_count"] == 2,
          str(cr))
    check("address reuse count",
          reuse_rep["matching"]["address_reuses_after_free_observed"] >= 1)

    # 错误路径：截断 / 无标记 / 交叠 / 同址未释放又分配
    def expect_error(payload: bytes, label: str) -> None:
        try:
            with tempfile.TemporaryDirectory() as td:
                a = TraceAnalyzer(tmp_dir=td)
                a.feed_bytes(payload)
                a.finish()
            check(label, False, "未报错")
        except TraceFormatError:
            check(label, True)

    expect_error(trace_bytes[: len(trace_bytes) // 2], "truncated trace -> error")
    expect_error(json.dumps({"traceEvents": [
        {"ph": "i", "name": "[memory]", "ts": 1,
         "args": {"Bytes": 10, "Addr": 1, "Device Type": 0}}]}).encode(),
        "no markers -> error")
    expect_error(json.dumps({"traceEvents": [
        {"ph": "X", "name": "ctc_chunk_0_recompute", "ts": 100, "dur": 100, "args": {}},
        {"ph": "X", "name": "ctc_chunk_0_backward", "ts": 150, "dur": 100, "args": {}}
    ]}).encode(), "overlap markers -> error")
    expect_error(json.dumps({"traceEvents": [
        {"ph": "X", "name": "ctc_chunk_0_recompute", "ts": 100, "dur": 100, "args": {}},
        {"ph": "i", "name": "[memory]", "ts": 110,
         "args": {"Bytes": 10, "Addr": 4096, "Device Type": 0}},
        {"ph": "i", "name": "[memory]", "ts": 120,
         "args": {"Bytes": 20, "Addr": 4096, "Device Type": 0}},
        {"ph": "X", "name": "ctc_chunk_1_recompute", "ts": 300, "dur": 50, "args": {}}
    ]}).encode(), "double alloc same addr -> error")

    # HTTP 端点（TestClient）
    p5 = client.post("/memory/analyze", content=reuse_bytes,
                     headers={"Content-Type": "application/json"})
    check("POST /memory/analyze 200 + reuse result",
          p5.status_code == 200
          and p5.json()["chunk_reports"][0]["surviving_bytes"] == 600,
          f"{p5.status_code} {p5.text[:160]}")
    p6 = client.post("/api/memory/analyze",
                     content=b'{"traceEvents": [',
                     headers={"Content-Type": "application/json"})
    check("POST /api/memory/analyze truncated -> 400", p6.status_code == 400,
          f"{p6.status_code}")

    print("\n" + "=" * 78)
    if FAILURES:
        print(f"SELF-CHECK FAILED: {len(FAILURES)} / {CHECKS} checks failed")
        for f in FAILURES:
            print("  -", f)
        return 1
    print(f"SELF-CHECK ALL PASSED: {CHECKS} checks")
    print(f"主样例最大绝对误差: loss={res_ex['comparison']['max_abs_loss_error']:.3e} "
          f"dW={res_ex['comparison']['max_abs_weight_grad_error']:.3e} "
          f"db={res_ex['comparison']['max_abs_bias_grad_error']:.3e}")
    print(f"主样例对齐峰值字节: {res_ex['alignment']['alignment_state_peak_bytes']}；"
          f"重算对齐帧数: {res_ex['alignment']['recomputed_alignment_frames']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

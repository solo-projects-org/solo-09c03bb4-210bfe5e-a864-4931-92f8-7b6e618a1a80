#!/usr/bin/env python3
"""导出单次分块 CTC 运行的 PyTorch Profiler Chrome Trace（profile_memory=True）。

用 ``torch.profiler.profile(activities=[CPU], profile_memory=True)`` 包裹**一次**
``run_verification`` 调用；阶段 B 每块的重算/反传区间由 ``record_function``
标记为 ``ctc_chunk_<i>_recompute`` / ``ctc_chunk_<i>_backward``，CPU 张量的
分配/释放作为 ``name="[memory]"`` 事件写入（``args.Addr``、带符号
``args.Bytes``）。导出的 JSON 可直接 POST 给流式分析接口：

    python scripts/export_trace.py \\
        --request examples/repeat_labels_across_chunks.json \\
        --out /tmp/ctc-trace.json
    curl -sS -X POST http://127.0.0.1:8000/memory/analyze \\
        -H 'Content-Type: application/json' \\
        --data-binary @/tmp/ctc-trace.json | python3 -m json.tool

用法：
    python scripts/export_trace.py [--request REQ.json] [--out trace.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.ctc_chunk import run_profiled_verification  # noqa: E402

DEFAULT_REQUEST = os.path.join(ROOT, "examples",
                               "repeat_labels_across_chunks.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "ctc_profile_trace.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", default=DEFAULT_REQUEST,
                        help="分块 CTC 核对请求 JSON（默认 examples 主样例）")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="Chrome Trace 导出路径")
    args = parser.parse_args()

    with open(args.request, "rb") as f:
        raw = json.loads(f.read().decode("utf-8"))

    result = run_profiled_verification(raw, args.out)
    size = os.path.getsize(args.out)
    print(f"trace exported: {args.out} ({size} bytes)")
    print("profiler:", json.dumps(result["profiler_trace"], ensure_ascii=False))
    if result.get("legal_alignment"):
        c = result["comparison"]
        print(f"verification passed={c['passed']} "
              f"max_abs_error={c['max_abs_error_overall']:.3e}")
    else:
        print("verification legal_alignment=false:", result.get("reason"))
    # 快速核对：导出的轨迹里确实带标记和内存事件
    with open(args.out, "rb") as f:
        tr = json.loads(f.read().decode("utf-8"))
    events = tr.get("traceEvents", [])
    n_mem = sum(1 for e in events if e.get("name") == "[memory]")
    markers = sorted({e["name"] for e in events
                      if isinstance(e.get("name"), str)
                      and e["name"].startswith("ctc_chunk_")})
    print(f"trace events={len(events)} memory_events={n_mem} markers={markers}")
    if n_mem == 0 or not markers:
        print("ERROR: 导出轨迹缺少内存事件或分块标记", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

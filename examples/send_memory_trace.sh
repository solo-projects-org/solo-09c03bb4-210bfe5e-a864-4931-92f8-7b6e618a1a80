#!/usr/bin/env bash
# 发送“地址复用”演示轨迹到流式内存分析接口并打印跨块存活结论。
#
# 该轨迹（examples/memory_address_reuse_trace.json）演示三件事：
#   1. 同址 Addr=0xA000 在块1 内先分配 1000 字节、释放，再同址分配 600 字节
#      （不同大小，模拟 CPU 缓存分配器复用），新的一笔留到块0 开始仍存活；
#   2. Addr=0xB000 的 400 字节恰在“下一块开始”时刻被释放，按规则算已释放；
#   3. 事件在文件中故意乱序，服务端按 (ts, 原文件序号) 归并，结论不受影响。
#
# 用法：
#   docker compose up --build          # 另一个终端
#   ./examples/send_memory_trace.sh
# 或指定地址 / 文件：
#   BASE_URL=http://127.0.0.1:8000 \
#   TRACE=examples/memory_address_reuse_trace.json \
#   ./examples/send_memory_trace.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
TRACE="${TRACE:-${SCRIPT_DIR}/memory_address_reuse_trace.json}"

echo "==> POST ${BASE_URL}/memory/analyze  (streaming, ${TRACE})"
# --data-binary 保持原始字节；服务端按任意字节边界增量解析 UTF-8 JSON
curl -sS -X POST "${BASE_URL}/memory/analyze" \
  -H 'Content-Type: application/json' \
  --data-binary "@${TRACE}" \
  | python3 -m json.tool

echo
echo "==> 只看跨块存活与匹配结论："
curl -sS -X POST "${BASE_URL}/memory/analyze" \
  -H 'Content-Type: application/json' \
  --data-binary "@${TRACE}" \
  | python3 -c '
import json, sys
r = json.load(sys.stdin)
print("处理顺序(块号):", r["processing_order"])
for c in r["chunk_reports"]:
    cid, nxt = c["chunk"], c["next_chunk"]
    ac, ab = c["allocations_in_chunk"], c["allocated_bytes_in_chunk"]
    sc, sb = c["surviving_allocations"], c["surviving_bytes"]
    fc = c["freed_at_or_before_boundary_count"]
    print("块 %s -> 下一块 %s: 本块分配 %d 笔/%d 字节, 到下一块开始仍存活 %d 笔/%d 字节, 边界前已释放 %d 笔"
          % (cid, nxt, ac, ab, sc, sb, fc))
t = r["last_chunk_report_at_trace_end"]
print("末块 %s (无下一块) 轨迹结束仍存活: %d 笔/%d 字节"
      % (t["chunk"], t["surviving_allocations"], t["surviving_bytes"]))
m = r["matching"]
print("同址释放后复用次数:", m["address_reuses_after_free_observed"],
      "| 无主释放略过:", m["unmatched_frees_skipped"])
b = r["bounded_resources"]
print("内存上限:", b["max_events_cap"], "外存段:", b["spill_run_files"],
      "临时文件峰值字节:", b["peak_temp_file_bytes"])
'

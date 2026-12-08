#!/usr/bin/env bash
# 发送「重复标签跨块」API 请求到核对服务并格式化输出响应。
#
# 用法：
#   docker compose up --build          # 另一个终端
#   ./examples/send_example.sh
# 或指定地址：
#   BASE_URL=http://127.0.0.1:8000 ./examples/send_example.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
REQ="${SCRIPT_DIR}/repeat_labels_across_chunks.json"

echo "==> POST ${BASE_URL}/verify"
echo "==> request: ${REQ}"
curl -sS -X POST "${BASE_URL}/verify" \
  -H 'Content-Type: application/json' \
  --data-binary "@${REQ}" \
  | python3 -m json.tool

echo
echo "==> 只看核对结论："
curl -sS -X POST "${BASE_URL}/verify" \
  -H 'Content-Type: application/json' \
  --data-binary "@${REQ}" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); c=r["comparison"]; print("legal_alignment:", r["legal_alignment"]); print("passed:", c["passed"], "max_abs_error:", c["max_abs_error_overall"]); a=r["alignment"]; print("alignment_state_peak_bytes:", a["alignment_state_peak_bytes"]); print("recomputed_alignment_frames:", a["recomputed_alignment_frames"])'

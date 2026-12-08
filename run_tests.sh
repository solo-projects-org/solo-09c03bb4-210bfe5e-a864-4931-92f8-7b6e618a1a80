#!/usr/bin/env bash
# 交付前自测入口：运行 app/selfcheck.py 的全部断言（242 项，含 CTC 核对与流式内存分析）。
# 优先使用项目 venv；不存在时用当前 python3（需已安装 torch/fastapi/httpx）。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY="${PYTHON:-}"
if [ -z "${PY}" ]; then
  if [ -x /tmp/ctc-venv/bin/python ]; then
    PY=/tmp/ctc-venv/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PY=python3
  else
    echo "no python interpreter found" >&2
    exit 2
  fi
fi

echo "Using interpreter: ${PY}"
exec "${PY}" -m app.selfcheck "$@"

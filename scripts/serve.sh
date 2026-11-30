#!/usr/bin/env bash
# Start the Mirage web app on http://127.0.0.1:${PORT:-7860}
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY=./.venv/bin/python
[[ -x "$PY" ]] || PY=./.venv/Scripts/python.exe
exec "$PY" -m mirage serve --port "${PORT:-7860}" "$@"

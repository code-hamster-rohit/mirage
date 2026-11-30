#!/usr/bin/env bash
# Mirage setup for Linux/macOS. Creates .venv with Python 3.11, installs PyTorch and Mirage.
# Usage: bash scripts/setup.sh [cu128|cu126|cpu]
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA="${1:-cu128}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  python3 -m pip install --user uv
  export PATH="$HOME/.local/bin:$PATH"
fi

uv python install 3.11
uv venv .venv --python 3.11
export VIRTUAL_ENV="$PWD/.venv"

if [[ "$CUDA" == "cpu" || "$(uname)" == "Darwin" ]]; then
  uv pip install torch torchaudio
else
  uv pip install torch torchaudio --index-url "https://download.pytorch.org/whl/${CUDA}"
fi
uv pip install -r requirements.txt
uv pip install -e . --no-deps

./.venv/bin/python -m mirage doctor
./.venv/bin/python -m mirage download
echo "Done. Start the app with: bash scripts/serve.sh  (then open http://127.0.0.1:7860)"

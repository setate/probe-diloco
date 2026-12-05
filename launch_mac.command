#!/bin/bash
set -e
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "[ProbeDiLoCo] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV_BIN="$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")"

if [ ! -d ".venv" ]; then
  echo "[ProbeDiLoCo] Creating macOS Apple Silicon (MPS) runtime..."
  "$UV_BIN" venv .venv --python 3.12
  "$UV_BIN" pip install --python .venv/bin/python torch fastapi uvicorn httpx numpy pywebview
fi

exec .venv/bin/python app/desktop_app.py

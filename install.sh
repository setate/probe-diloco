#!/usr/bin/env bash
# ProbeDiLoCo macOS / Linux One-Line Installer & Auto-Updating Launcher
# Usage: curl -LsSf https://raw.githubusercontent.com/setate/probe-diloco/main/install.sh | sh
set -euo pipefail

BASE_DIR="$HOME/.probe-diloco"
CODE_DIR="$BASE_DIR/app_code"
VENV_DIR="$BASE_DIR/runtime"
VER_FILE="$CODE_DIR/VERSION"
PY_BIN="$VENV_DIR/bin/python"
API_URL="https://api.github.com/repos/setate/probe-diloco/releases/latest"

mkdir -p "$BASE_DIR"

echo "[ProbeDiLoCo] 최신 버전 확인 중..."
RELEASE_JSON="$(curl -fsSL -H 'User-Agent: ProbeDiLoCo-Installer' "$API_URL")"
TAG="$(printf '%s' "$RELEASE_JSON" | python3 -c 'import sys,json; print(json.load(sys.stdin)["tag_name"])')"
ZIP_URL="$(printf '%s' "$RELEASE_JSON" | python3 -c 'import sys,json; print(json.load(sys.stdin)["zipball_url"])')"
LOCAL_VER="$(cat "$VER_FILE" 2>/dev/null || true)"

if [ "$LOCAL_VER" != "$TAG" ] || [ ! -f "$CODE_DIR/app/desktop_app.py" ]; then
  echo "[ProbeDiLoCo] $TAG 다운로드 중..."
  TMP_ZIP="$BASE_DIR/release.zip"
  TMP_DIR="$BASE_DIR/extract_tmp"
  curl -fsSL -H 'User-Agent: ProbeDiLoCo-Installer' -o "$TMP_ZIP" "$ZIP_URL"
  rm -rf "$TMP_DIR"
  mkdir -p "$TMP_DIR"
  python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$TMP_ZIP" "$TMP_DIR"
  INNER="$(find "$TMP_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  rm -rf "$CODE_DIR"
  mv "$INNER" "$CODE_DIR"
  printf '%s' "$TAG" > "$VER_FILE"
  rm -rf "$TMP_ZIP" "$TMP_DIR"
  echo "[ProbeDiLoCo] $TAG 설치 완료!"
fi

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "[ProbeDiLoCo] 공식 uv 런타임 매니저 설치 중..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV_BIN="$(command -v uv 2>/dev/null || echo "$HOME/.local/bin/uv")"

READY_MARKER="$BASE_DIR/runtime_ready_v1"
if [ ! -x "$PY_BIN" ] || [ ! -f "$READY_MARKER" ]; then
  echo "[ProbeDiLoCo] Python 3.12 + PyTorch 런타임 설치 중 (최초 1회, 약 1분)..."
  "$UV_BIN" venv "$VENV_DIR" --python 3.12
  if [ "$(uname -s)" = "Darwin" ]; then
    "$UV_BIN" pip install --python "$PY_BIN" torch fastapi uvicorn httpx numpy pywebview
  else
    "$UV_BIN" pip install --python "$PY_BIN" torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    "$UV_BIN" pip install --python "$PY_BIN" fastapi uvicorn httpx numpy pywebview
  fi
  echo "ok" > "$READY_MARKER"
fi

# macOS Desktop double-click shortcut
if [ "$(uname -s)" = "Darwin" ] && [ -d "$HOME/Desktop" ]; then
  cat << 'EOS' > "$HOME/Desktop/ProbeDiLoCo.command"
#!/bin/bash
exec "$HOME/.probe-diloco/runtime/bin/python" "$HOME/.probe-diloco/app_code/app/launcher.py"
EOS
  chmod +x "$HOME/Desktop/ProbeDiLoCo.command"
  echo "[ProbeDiLoCo] 바탕화면에 'ProbeDiLoCo.command' 바로가기 생성 완료!"
fi

echo "[ProbeDiLoCo] 앱을 실행합니다..."
export PYTHONPATH="$CODE_DIR"
exec "$PY_BIN" "$CODE_DIR/app/desktop_app.py"

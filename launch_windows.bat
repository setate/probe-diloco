@echo off
setlocal
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
  if not exist "%USERPROFILE%\.local\bin\uv.exe" (
    echo [ProbeDiLoCo] Installing uv...
    powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  )
)

set "UV_BIN=uv"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_BIN=%USERPROFILE%\.local\bin\uv.exe"

if not exist ".venv" (
  echo [ProbeDiLoCo] Creating Windows NVIDIA CUDA runtime...
  "%UV_BIN%" venv .venv --python 3.12
  "%UV_BIN%" pip install --python .venv\Scripts\python.exe torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  "%UV_BIN%" pip install --python .venv\Scripts\python.exe fastapi uvicorn httpx numpy pywebview
)

.venv\Scripts\python.exe app\desktop_app.py
pause

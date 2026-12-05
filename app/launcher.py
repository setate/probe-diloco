"""
Lightweight Standalone Launcher for PyInstaller (.app on macOS / .exe on Windows).
Keeps the downloadable installer tiny (~15-25 MB) by bootstrapping an isolated
Python 3.12 + PyTorch (CUDA on Windows NVIDIA / MPS on macOS Apple Silicon) runtime
into ~/.probe-diloco/runtime on first launch, then opening the native Desktop App.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

RUNTIME_DIR = Path.home() / '.probe-diloco'
VENV_DIR = RUNTIME_DIR / 'runtime'
APP_SRC = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent.parent))


def find_uv() -> str | None:
    for cand in [
        shutil.which('uv'),
        str(Path.home() / '.local' / 'bin' / ('uv.exe' if platform.system() == 'Windows' else 'uv')),
        str(Path.home() / '.cargo' / 'bin' / ('uv.exe' if platform.system() == 'Windows' else 'uv')),
    ]:
        if cand and os.path.isfile(cand):
            return cand
    return None


def ensure_uv() -> str:
    uv = find_uv()
    if uv:
        return uv
    print('[ProbeDiLoCo] Installing uv package manager...', flush=True)
    if platform.system() == 'Windows':
        subprocess.check_call(
            ['powershell', '-ExecutionPolicy', 'Bypass', '-Command', 'irm https://astral.sh/uv/install.ps1 | iex']
        )
    else:
        subprocess.check_call(['sh', '-c', 'curl -LsSf https://astral.sh/uv/install.sh | sh'])
    uv = find_uv()
    if not uv:
        raise RuntimeError('Failed to install uv automatically. Please install uv from https://docs.astral.sh/uv/')
    return uv


def ensure_runtime() -> Path:
    is_win = platform.system() == 'Windows'
    py_exe = VENV_DIR / ('Scripts/python.exe' if is_win else 'bin/python')
    marker = RUNTIME_DIR / 'runtime_ready_v1'

    if py_exe.exists() and marker.exists():
        return py_exe

    uv = ensure_uv()
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    print('[ProbeDiLoCo] Setting up isolated Python 3.12 + PyTorch runtime (first launch only)...', flush=True)
    subprocess.check_call([uv, 'venv', str(VENV_DIR), '--python', '3.12'])

    if is_win or platform.system() == 'Linux':
        # Install CUDA-enabled PyTorch (cu124 supports SM70 V100 through SM90+)
        subprocess.check_call([
            uv, 'pip', 'install', '--python', str(py_exe),
            'torch==2.6.0', '--index-url', 'https://download.pytorch.org/whl/cu124',
        ])
    else:
        # macOS Apple Silicon (Metal / MPS built in)
        subprocess.check_call([uv, 'pip', 'install', '--python', str(py_exe), 'torch'])

    subprocess.check_call([
        uv, 'pip', 'install', '--python', str(py_exe),
        'fastapi', 'uvicorn', 'httpx', 'numpy', 'pywebview',
    ])
    marker.write_text('ok', encoding='utf-8')
    return py_exe


def main():
    py_exe = ensure_runtime()
    desktop_script = APP_SRC / 'app' / 'desktop_app.py'
    if not desktop_script.exists():
        desktop_script = Path(__file__).resolve().parent / 'desktop_app.py'
    env = os.environ.copy()
    env['PYTHONPATH'] = str(desktop_script.parent.parent)
    subprocess.check_call([str(py_exe), str(desktop_script)], env=env)


if __name__ == '__main__':
    main()

"""
Lightweight Auto-Updating Standalone Launcher for PyInstaller (.app on macOS / .exe on Windows).

On every launch:
  1. Checks GitHub Releases (setate/probe-diloco) for the latest release tag.
  2. If a newer version exists than ~/.probe-diloco/app_code/VERSION, automatically
     downloads the release zipball, atomically extracts it, and runs the updated app!
  3. Bootstraps an isolated Python 3.12 + PyTorch (CUDA on Windows / MPS on macOS) runtime
     into ~/.probe-diloco/runtime on first launch only.
"""

import io
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

RUNTIME_DIR = Path.home() / '.probe-diloco'
VENV_DIR = RUNTIME_DIR / 'runtime'
CODE_DIR = RUNTIME_DIR / 'app_code'
VER_FILE = CODE_DIR / 'VERSION'
APP_SRC = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent.parent))

RELEASES_API = 'https://api.github.com/repos/setate/probe-diloco/releases/latest'


def _parse_ver(v: str) -> tuple[int, ...]:
    v = (v or '0.0.0').strip().lstrip('vV')
    parts = [''.join(c for c in seg if c.isdigit()) for seg in v.split('.')]
    nums = [int(p) if p else 0 for p in parts]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])


def self_update_code() -> Path:
    """Pull latest release source from GitHub into ~/.probe-diloco/app_code if newer."""
    local_ver = VER_FILE.read_text(encoding='utf-8').strip() if VER_FILE.exists() else '0.0.0'
    try:
        req = urllib.request.Request(RELEASES_API, headers={'User-Agent': 'ProbeDiLoCo-Launcher'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            info = json.loads(resp.read().decode('utf-8'))
        latest_tag = str(info.get('tag_name', '')).strip()
        zip_url = info.get('zipball_url')
        if latest_tag and zip_url and _parse_ver(latest_tag) > _parse_ver(local_ver):
            print(f'[Auto-Update] 새 버전 발견: {local_ver} -> {latest_tag} 다운로드 중...', flush=True)
            zreq = urllib.request.Request(zip_url, headers={'User-Agent': 'ProbeDiLoCo-Launcher'})
            with urllib.request.urlopen(zreq, timeout=30) as zresp:
                zdata = zresp.read()
            tmp_dir = RUNTIME_DIR / 'app_code_tmp'
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
                zf.extractall(tmp_dir)
            roots = [p for p in tmp_dir.iterdir() if p.is_dir()]
            if roots:
                extracted_root = roots[0]
                if CODE_DIR.exists():
                    shutil.rmtree(CODE_DIR)
                shutil.move(str(extracted_root), str(CODE_DIR))
                VER_FILE.write_text(latest_tag, encoding='utf-8')
                print(f'[Auto-Update] {latest_tag} 업데이트 완료!', flush=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as e:
        print(f'[Auto-Update] 업데이트 확인 건너뜀 ({e})', flush=True)

    if (CODE_DIR / 'app' / 'desktop_app.py').exists():
        return CODE_DIR
    return APP_SRC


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


def _find_signed_win_python() -> str | None:
    local = Path(os.environ.get('LOCALAPPDATA', ''))
    cands = [
        local / 'Programs' / 'Python' / 'Python312' / 'python.exe',
        local / 'Programs' / 'Python' / 'Python311' / 'python.exe',
        Path('C:/Program Files/Python312/python.exe'),
        Path('C:/Program Files/Python311/python.exe'),
    ]
    for c in cands:
        if c.exists():
            return str(c)
    for name in ('python3.12', 'python3.11', 'python'):
        p = shutil.which(name)
        if p and 'WindowsApps' not in p:
            return p
    return None


def ensure_runtime() -> Path:
    is_win = platform.system() == 'Windows'
    py_exe = VENV_DIR / ('Scripts/python.exe' if is_win else 'bin/python')
    marker = RUNTIME_DIR / 'runtime_ready_v2'

    if py_exe.exists() and marker.exists():
        return py_exe

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if VENV_DIR.exists():
        shutil.rmtree(VENV_DIR, ignore_errors=True)

    if is_win:
        sys_py = _find_signed_win_python()
        if not sys_py:
            print('[ProbeDiLoCo] Installing official signed Python 3.12 via winget...', flush=True)
            subprocess.check_call([
                'winget', 'install', '-e', '--id', 'Python.Python.3.12',
                '--scope', 'user', '--accept-source-agreements', '--accept-package-agreements',
            ])
            sys_py = _find_signed_win_python()
        if not sys_py:
            raise RuntimeError('Official Python 3.12 not found. Install from https://www.python.org/downloads/')
        subprocess.check_call([sys_py, '-m', 'venv', str(VENV_DIR)])
        subprocess.check_call([str(py_exe), '-m', 'pip', 'install', '--upgrade', 'pip'])
        subprocess.check_call([
            str(py_exe), '-m', 'pip', 'install',
            'torch==2.6.0', '--index-url', 'https://download.pytorch.org/whl/cu124',
        ])
        subprocess.check_call([
            str(py_exe), '-m', 'pip', 'install',
            'fastapi', 'uvicorn', 'httpx', 'numpy', 'pywebview',
        ])
    else:
        uv = ensure_uv()
        print('[ProbeDiLoCo] Setting up isolated Python 3.12 + PyTorch runtime (first launch only)...', flush=True)
        subprocess.check_call([uv, 'venv', str(VENV_DIR), '--python', '3.12'])
        if platform.system() == 'Linux':
            subprocess.check_call([
                uv, 'pip', 'install', '--python', str(py_exe),
                'torch==2.6.0', '--index-url', 'https://download.pytorch.org/whl/cu124',
            ])
        else:
            subprocess.check_call([uv, 'pip', 'install', '--python', str(py_exe), 'torch'])
        subprocess.check_call([
            uv, 'pip', 'install', '--python', str(py_exe),
            'fastapi', 'uvicorn', 'httpx', 'numpy', 'pywebview',
        ])

    marker.write_text('ok', encoding='utf-8')
    return py_exe


def main():
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    src_root = self_update_code()
    py_exe = ensure_runtime()
    desktop_script = src_root / 'app' / 'desktop_app.py'
    env = os.environ.copy()
    env['PYTHONPATH'] = str(src_root)
    subprocess.check_call([str(py_exe), str(desktop_script)], env=env)


if __name__ == '__main__':
    main()

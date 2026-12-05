"""
ProbeDiLoCo Native Desktop Contributor App (macOS Apple Silicon & Windows NVIDIA)

Opens a clean native OS WebView window (WKWebView on macOS / Edge WebView2 on Windows)
giving contributors complete control over their GPU:
  - Quiet / Balanced / Turbo presets
  - Live max temperature & max VRAM controls
  - Auto-pause on laptop battery & auto-yield when games/editors use GPU
  - Real-time GPU temp, power, VRAM, tok/s, round progress & logs
  - One-click safe stop (releases lease & frees VRAM immediately)
"""

import json
import os
import platform
import socket
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import httpx
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from shared.version import APP_VERSION, RELEASES_API, RELEASES_PAGE, is_version_allowed, parse_version
from worker.engine import DiLoCoWorker
from worker.gpu_guard import GPUGuard, GuardPolicy, apply_preset, detect_hardware

CONFIG_DIR = Path.home() / '.probe-diloco'
CONFIG_PATH = CONFIG_DIR / 'config.json'


def load_saved_config() -> dict:
    defaults = {
        'server_url': 'http://127.0.0.1:8800',
        'token': '',
        'node_name': socket.gethostname(),
        'mode': 'balanced',
        'target_temp_c': 78,
        'max_vram_gb': 0,
        'pause_on_battery': True,
        'yield_to_other_apps': True,
        'quant': 'int8',
    }
    if CONFIG_PATH.exists():
        try:
            defaults.update(json.loads(CONFIG_PATH.read_text(encoding='utf-8')))
        except Exception:
            pass
    return defaults


def save_config(cfg: dict):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')


class AppController:
    def __init__(self):
        self.lock = threading.RLock()
        self.hw = detect_hardware()
        self.idle_guard = GPUGuard(self.hw, GuardPolicy())
        self.cfg = load_saved_config()
        self.worker: Optional[DiLoCoWorker] = None
        self.thread: Optional[threading.Thread] = None
        self.logs: deque[str] = deque(maxlen=150)
        self.update_info = {
            'app_version': APP_VERSION,
            'latest_version': APP_VERSION,
            'min_version': APP_VERSION,
            'update_available': False,
            'update_required': False,
            'release_url': RELEASES_PAGE,
        }
        self._append_log(f"ProbeDiLoCo v{APP_VERSION} | GPU: {self.hw['name']} ({self.hw['backend'].upper()}, {self.hw['vram_gb']} GB)")
        threading.Thread(target=self.check_updates, daemon=True).start()

    def check_updates(self, server_url: Optional[str] = None):
        latest = APP_VERSION
        min_ver = APP_VERSION
        rel_url = RELEASES_PAGE
        # 1. Check GitHub Releases
        try:
            r = httpx.get(RELEASES_API, headers={'User-Agent': 'ProbeDiLoCo-App'}, timeout=5.0)
            if r.status_code == 200:
                tag = str(r.json().get('tag_name', '')).strip().lstrip('vV')
                if tag:
                    latest = tag
        except Exception:
            pass
        # 2. Check Coordinator min_version
        surl = (server_url or self.cfg.get('server_url') or '').strip().rstrip('/')
        if surl:
            try:
                r = httpx.get(f'{surl}/api/version', timeout=4.0)
                if r.status_code == 200:
                    d = r.json()
                    min_ver = str(d.get('min_version', min_ver)).lstrip('vV')
                    rel_url = d.get('release_url', rel_url)
            except Exception:
                pass

        upd_avail = parse_version(latest) > parse_version(APP_VERSION)
        upd_req = not is_version_allowed(APP_VERSION, min_ver)
        with self.lock:
            self.update_info = {
                'app_version': APP_VERSION,
                'latest_version': latest,
                'min_version': min_ver,
                'update_available': upd_avail,
                'update_required': upd_req,
                'release_url': rel_url,
            }
        if upd_req:
            self._append_log(f'[업데이트 필수] 현재 v{APP_VERSION} < 서버 최소 v{min_ver} -> 업데이트 전까지 기여 차단됨')
        elif upd_avail:
            self._append_log(f'[새 버전 알림] v{latest} 출시됨 (앱 재시작 시 자동 업데이트)')
        return self.update_info

    def _append_log(self, line: str):
        self.logs.append(line)

    def start_worker(self, req: dict):
        with self.lock:
            if self.worker is not None and self.thread is not None and self.thread.is_alive():
                return {'ok': False, 'error': '이미 실행 중입니다.'}

            self.cfg.update(req)
            save_config(self.cfg)

            uinfo = self.check_updates(self.cfg.get('server_url'))
            if uinfo.get('update_required'):
                return {'ok': False, 'error': f"구버전(v{APP_VERSION})은 기여할 수 없습니다. 최소 v{uinfo['min_version']} 이상으로 업데이트해 주세요."}

            policy = GuardPolicy()
            apply_preset(policy, self.cfg['mode'])
            if float(self.cfg.get('target_temp_c', 0)) > 0:
                policy.target_temp_c = float(self.cfg['target_temp_c'])
                policy.emergency_temp_c = max(policy.target_temp_c + 6.0, 80.0)
            policy.max_vram_gb = float(self.cfg.get('max_vram_gb', 0))
            policy.pause_on_battery = bool(self.cfg.get('pause_on_battery', True))
            policy.yield_to_other_apps = bool(self.cfg.get('yield_to_other_apps', True))

            self.worker = DiLoCoWorker(
                server_url=self.cfg['server_url'],
                token=self.cfg['token'],
                node_name=self.cfg['node_name'],
                policy=policy,
                quant=self.cfg.get('quant', 'int8'),
                on_log=self._append_log,
            )
            self.thread = threading.Thread(target=self.worker.run_forever, daemon=True)
            self.thread.start()
            return {'ok': True}

    def update_live_policy(self, req: dict):
        with self.lock:
            self.cfg.update(req)
            save_config(self.cfg)
            if self.worker is not None:
                p = self.worker.policy
                if 'mode' in req:
                    apply_preset(p, req['mode'])
                if 'target_temp_c' in req and float(req['target_temp_c']) > 0:
                    p.target_temp_c = float(req['target_temp_c'])
                    p.emergency_temp_c = max(p.target_temp_c + 6.0, 80.0)
                if 'max_vram_gb' in req:
                    p.max_vram_gb = float(req['max_vram_gb'])
                if 'pause_on_battery' in req:
                    p.pause_on_battery = bool(req['pause_on_battery'])
                if 'yield_to_other_apps' in req:
                    p.yield_to_other_apps = bool(req['yield_to_other_apps'])
                self._append_log(f"[설정 적용] 모드={p.mode}, 온도상한={p.target_temp_c:.0f}℃, VRAM상한={p.max_vram_gb}GB")
            return {'ok': True}

    def toggle_pause(self):
        with self.lock:
            if self.worker is None:
                return {'ok': False}
            if self.worker.user_paused.is_set():
                self.worker.user_paused.clear()
                self._append_log('학습 재개됨')
            else:
                self.worker.user_paused.set()
                self._append_log('사용자 요청으로 일시정지됨')
            return {'ok': True, 'paused': self.worker.user_paused.is_set()}

    def stop_worker(self):
        with self.lock:
            if self.worker is not None:
                self.worker.stop()
            return {'ok': True}

    def get_state(self) -> dict:
        with self.lock:
            running = self.worker is not None and self.thread is not None and self.thread.is_alive()
            if self.worker is not None:
                status = self.worker.snapshot_status()
            else:
                self.idle_guard.poll()
                status = {
                    'state': 'idle',
                    'status_msg': '참여 대기 중',
                    'backend': self.hw['backend'],
                    'gpu_name': self.hw['name'],
                    'vram_total_gb': self.hw['vram_gb'],
                    'vram_used_gb': round(self.idle_guard.vram_used_gb, 2),
                    'gpu_util_pct': round(self.idle_guard.gpu_util_pct, 1),
                    'temp_c': round(self.idle_guard.temp_c, 1),
                    'power_w': round(self.idle_guard.power_w, 1),
                    'tps': 0.0,
                    'loss': 0.0,
                    'version': 0,
                    'tokens_contributed': 0,
                    'merges_done': 0,
                    'micro_batch': 0,
                    'ckpt_mode': '-',
                    'round_progress': 0.0,
                    'paused': False,
                    'pause_reason': '',
                }
            return {
                'running': running,
                'os': platform.system(),
                'config': self.cfg,
                'update': self.update_info,
                'status': status,
                'logs': list(self.logs)[-60:],
            }


APP_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ProbeDiLoCo Contributor</title>
<style>
  :root { --bg:#0c111b; --card:#141c2b; --border:#24324a; --fg:#eef2f7; --muted:#8c9cb5; --primary:#4f8cff; --green:#34d399; --yellow:#fbbf24; --red:#f87171; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); padding:16px; font-size:13px; }
  .wrap { max-width:860px; margin:0 auto; display:grid; gap:12px; }
  .top { display:flex; justify-content:space-between; align-items:center; padding-bottom:10px; border-bottom:1px solid var(--border); }
  .brand { font-size:17px; font-weight:700; display:flex; align-items:center; gap:8px; }
  .pill { font-size:11px; padding:3px 9px; border-radius:999px; background:rgba(79,140,255,.15); color:var(--primary); border:1px solid rgba(79,140,255,.35); font-family:ui-monospace,monospace; }
  .grid2 { display:grid; grid-template-columns:1.1fr 1fr; gap:12px; }
  @media (max-width:720px){ .grid2{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; display:grid; gap:10px; }
  .ctitle { font-size:12px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.4px; }
  label { display:grid; gap:4px; font-size:12px; color:var(--muted); }
  input[type=text], input[type=password] { width:100%; background:#0c111b; color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:8px 10px; font-size:12px; outline:none; }
  input[type=text]:focus, input[type=password]:focus { border-color:var(--primary); }
  .modes { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; }
  .mbtn { background:#0c111b; color:var(--muted); border:1px solid var(--border); border-radius:8px; padding:8px 6px; cursor:pointer; font-size:12px; font-weight:600; text-align:center; }
  .mbtn.active { background:rgba(79,140,255,.18); color:var(--fg); border-color:var(--primary); }
  .row { display:flex; justify-content:space-between; align-items:center; gap:10px; }
  .chk { display:flex; align-items:center; gap:6px; font-size:12px; color:var(--fg); cursor:pointer; }
  .actions { display:flex; gap:8px; }
  .btn { flex:1; border:none; border-radius:9px; padding:10px 14px; font-weight:700; font-size:13px; cursor:pointer; }
  .btn-start { background:var(--primary); color:#fff; }
  .btn-pause { background:#2a3548; color:var(--fg); }
  .btn-stop { background:rgba(248,113,113,.16); color:var(--red); border:1px solid rgba(248,113,113,.35); }
  .btn:disabled { opacity:.4; cursor:not-allowed; }
  .metrics { display:grid; grid-template-columns:repeat(2,1fr); gap:8px; }
  .mbox { background:#0c111b; border:1px solid var(--border); border-radius:9px; padding:10px; }
  .mlbl { font-size:11px; color:var(--muted); }
  .mval { font-size:18px; font-weight:700; font-family:ui-monospace,monospace; margin-top:2px; }
  .bar-bg { height:8px; background:#0c111b; border-radius:999px; overflow:hidden; border:1px solid var(--border); }
  .bar-fg { height:100%; background:linear-gradient(90deg, var(--primary), var(--green)); width:0%; transition:width .3s; }
  .logs { background:#090d14; border:1px solid var(--border); border-radius:10px; padding:10px; font-family:ui-monospace,monospace; font-size:11px; color:#b8c7dc; height:145px; overflow-y:auto; white-space:pre-wrap; line-height:1.45; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="brand">⚡ ProbeDiLoCo Contributor <span class="pill" id="ver-pill">v0.2.0</span></div>
    <span class="pill" id="gpu-pill">GPU 감지 중...</span>
  </div>
  <div id="upd-banner" style="display:none; background:rgba(248,113,113,.14); border:1px solid rgba(248,113,113,.45); border-radius:10px; padding:10px 14px; align-items:center; justify-content:space-between; gap:10px;">
    <span id="upd-msg" style="font-weight:600; color:#fecaca;"></span>
    <a id="upd-link" href="#" target="_blank" style="background:#ef4444; color:#fff; text-decoration:none; padding:6px 12px; border-radius:7px; font-weight:700; font-size:12px;">최신 버전 받기</a>
  </div>

  <div class="grid2">
    <!-- Left: Controls -->
    <div class="card">
      <div class="ctitle">클러스터 연결 & GPU 보호 설정</div>
      <label>코디네이터 주소 (외부 도메인 또는 LAN)
        <input id="server_url" type="text" placeholder="https://train.yourdomain.com" />
      </label>
      <div class="row">
        <label style="flex:1">참여 토큰
          <input id="token" type="password" placeholder="Bearer 토큰" />
        </label>
        <label style="flex:1">내 기기 이름
          <input id="node_name" type="text" placeholder="my-macbook" />
        </label>
      </div>

      <div>
        <div class="mlbl" style="margin-bottom:5px;">GPU 부하 모드</div>
        <div class="modes">
          <button class="mbtn" id="m-quiet" onclick="pickMode('quiet')">🌙 조용 (50%)</button>
          <button class="mbtn" id="m-balanced" onclick="pickMode('balanced')">⚖️ 균형 (80%)</button>
          <button class="mbtn" id="m-turbo" onclick="pickMode('turbo')">🚀 최대 (100%)</button>
        </div>
      </div>

      <div class="row">
        <label style="flex:1">온도 상한: <strong id="lbl-temp">78℃</strong>
          <input id="target_temp_c" type="range" min="65" max="85" value="78" oninput="document.getElementById('lbl-temp').textContent=this.value+'℃'" onchange="pushPolicy()" />
        </label>
        <label style="flex:1">VRAM 상한: <strong id="lbl-vram">자동</strong>
          <input id="max_vram_gb" type="range" min="0" max="48" step="2" value="0" oninput="document.getElementById('lbl-vram').textContent=+this.value?this.value+' GB':'자동'" onchange="pushPolicy()" />
        </label>
      </div>

      <div class="row">
        <label class="chk"><input id="pause_on_battery" type="checkbox" checked onchange="pushPolicy()" /> 배터리 전환 시 자동 일시정지</label>
        <label class="chk"><input id="yield_to_other_apps" type="checkbox" checked onchange="pushPolicy()" /> 게임/앱 감지 시 GPU 양보</label>
      </div>

      <div class="actions">
        <button class="btn btn-start" id="btn-start" onclick="doStart()">연산 참여 시작</button>
        <button class="btn btn-pause" id="btn-pause" onclick="doPause()" disabled>일시정지</button>
        <button class="btn btn-stop" id="btn-stop" onclick="doStop()" disabled>안전 종료</button>
      </div>
    </div>

    <!-- Right: Live Telemetry -->
    <div class="card">
      <div class="row">
        <div class="ctitle">실시간 상태</div>
        <span class="pill" id="state-pill">대기 중</span>
      </div>
      <div class="metrics">
        <div class="mbox"><div class="mlbl">학습 속도</div><div class="mval" id="v-tps">0 tok/s</div></div>
        <div class="mbox">
          <div class="row"><span class="mlbl">GPU 사용률</span><span class="mlbl" id="v-temp">-</span></div>
          <div class="mval" id="v-util">0%</div>
          <div class="bar-bg" style="margin-top:6px;height:5px;"><div class="bar-fg" id="v-util-bar" style="background:linear-gradient(90deg,var(--green),var(--yellow),var(--red));"></div></div>
        </div>
        <div class="mbox"><div class="mlbl">VRAM 사용</div><div class="mval" id="v-vram">0.0 GB</div></div>
        <div class="mbox"><div class="mlbl">누적 기여</div><div class="mval" id="v-tok">0.0M</div></div>
      </div>
      <div>
        <div class="row" style="margin-bottom:4px; font-size:11px; color:var(--muted);">
          <span id="v-prof">프로필: 대기 중</span>
          <span id="v-pct">0%</span>
        </div>
        <div class="bar-bg"><div class="bar-fg" id="v-bar"></div></div>
      </div>
      <div class="logs" id="logs"></div>
    </div>
  </div>
</div>
<script>
let curMode = 'balanced';
let hydrated = false;

function highlightMode(m) {
  curMode = m;
  ['quiet','balanced','turbo'].forEach(k => {
    document.getElementById('m-' + k).classList.toggle('active', k === m);
  });
}

function pickMode(m) {
  highlightMode(m);
  const t = m === 'quiet' ? 70 : (m === 'balanced' ? 78 : 83);
  document.getElementById('target_temp_c').value = t;
  document.getElementById('lbl-temp').textContent = t + '℃';
  pushPolicy();
}

function gatherCfg() {
  return {
    server_url: document.getElementById('server_url').value.trim(),
    token: document.getElementById('token').value.trim(),
    node_name: document.getElementById('node_name').value.trim() || 'worker',
    mode: curMode,
    target_temp_c: +document.getElementById('target_temp_c').value,
    max_vram_gb: +document.getElementById('max_vram_gb').value,
    pause_on_battery: document.getElementById('pause_on_battery').checked,
    yield_to_other_apps: document.getElementById('yield_to_other_apps').checked,
  };
}

async function doStart() {
  await fetch('/local/start', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(gatherCfg()) });
  poll();
}
async function pushPolicy() {
  await fetch('/local/policy', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(gatherCfg()) });
}
async function doPause() { await fetch('/local/pause', { method:'POST' }); poll(); }
async function doStop() { await fetch('/local/stop', { method:'POST' }); poll(); }

async function poll() {
  try {
    const d = await (await fetch('/local/state')).json();
    const s = d.status;
    if (!hydrated) {
      hydrated = true;
      document.getElementById('server_url').value = d.config.server_url || '';
      document.getElementById('token').value = d.config.token || '';
      document.getElementById('node_name').value = d.config.node_name || '';
      document.getElementById('target_temp_c').value = d.config.target_temp_c || 78;
      document.getElementById('lbl-temp').textContent = (d.config.target_temp_c || 78) + '℃';
      document.getElementById('max_vram_gb').value = d.config.max_vram_gb || 0;
      document.getElementById('lbl-vram').textContent = d.config.max_vram_gb ? d.config.max_vram_gb + ' GB' : '자동';
      document.getElementById('pause_on_battery').checked = !!d.config.pause_on_battery;
      document.getElementById('yield_to_other_apps').checked = !!d.config.yield_to_other_apps;
      highlightMode(d.config.mode || 'balanced');
    }
    document.getElementById('gpu-pill').textContent = `${s.gpu_name} (${s.backend.toUpperCase()} · ${s.vram_total_gb}GB)`;
    document.getElementById('state-pill').textContent = s.pause_reason || s.status_msg || s.state;
    document.getElementById('v-tps').textContent = Math.round(s.tps).toLocaleString() + ' tok/s';
    const util = Math.round(s.gpu_util_pct || 0);
    document.getElementById('v-util').textContent = util + '%';
    document.getElementById('v-util-bar').style.width = Math.min(100, Math.max(0, util)) + '%';
    document.getElementById('v-temp').textContent = s.temp_c ? `${s.temp_c}℃ · ${s.power_w}W` : (s.backend === 'mps' ? 'Metal' : '');
    document.getElementById('v-vram').textContent = `${s.vram_used_gb} / ${s.vram_total_gb} GB`;
    document.getElementById('v-tok').textContent = `${(s.tokens_contributed/1e6).toFixed(2)}M (${s.merges_done}회)`;
    document.getElementById('v-prof').textContent = s.micro_batch ? `bs=${s.micro_batch} · ckpt=${s.ckpt_mode} · v${s.version} · loss=${s.loss}` : '프로필: 시작 시 자동 튜닝';
    const pct = Math.round((s.round_progress || 0) * 100);
    document.getElementById('v-pct').textContent = pct + '%';
    document.getElementById('v-bar').style.width = pct + '%';

    const u = d.update || {};
    document.getElementById('ver-pill').textContent = 'v' + (u.app_version || '0.2.0');
    const ub = document.getElementById('upd-banner');
    if (u.update_required || u.update_available) {
      ub.style.display = 'flex';
      document.getElementById('upd-link').href = u.release_url || '#';
      document.getElementById('upd-msg').textContent = u.update_required
        ? `⛔ 구버전(v${u.app_version})은 기여가 차단되었습니다. 최소 v${u.min_version} 이상으로 업데이트(또는 앱 재시작)해 주세요.`
        : `✨ 새 버전(v${u.latest_version})이 있습니다! 앱을 재시작하면 자동 업데이트됩니다.`;
    } else {
      ub.style.display = 'none';
    }
    document.getElementById('btn-start').disabled = d.running || !!u.update_required;
    document.getElementById('btn-pause').disabled = !d.running;
    document.getElementById('btn-pause').textContent = s.paused ? '재개' : '일시정지';
    document.getElementById('btn-stop').disabled = !d.running;

    const logEl = document.getElementById('logs');
    logEl.textContent = (d.logs || []).join('\\n');
    logEl.scrollTop = logEl.scrollHeight;
  } catch (e) {}
}
poll();
setInterval(poll, 1500);
</script>
</body>
</html>
"""


def build_local_api(ctrl: AppController) -> FastAPI:
    api = FastAPI(title='ProbeDiLoCo Desktop UI')

    @api.get('/', response_class=HTMLResponse)
    def index():
        return APP_HTML

    @api.get('/local/state')
    def local_state():
        return ctrl.get_state()

    @api.post('/local/start')
    def local_start(payload: dict):
        return ctrl.start_worker(payload)

    @api.post('/local/policy')
    def local_policy(payload: dict):
        return ctrl.update_live_policy(payload)

    @api.post('/local/pause')
    def local_pause():
        return ctrl.toggle_pause()

    @api.post('/local/stop')
    def local_stop():
        return ctrl.stop_worker()

    return api


def main():
    port = int(os.environ.get('DILOCO_UI_PORT', '8801'))
    ctrl = AppController()
    api = build_local_api(ctrl)

    srv_thread = threading.Thread(
        target=lambda: uvicorn.run(api, host='127.0.0.1', port=port, log_level='warning'),
        daemon=True,
    )
    srv_thread.start()
    time.sleep(0.6)
    url = f'http://127.0.0.1:{port}'

    try:
        if platform.system() == 'Windows':
            raise ImportError('Use native Edge app window on Windows for Smart App Control compatibility')
        import webview
        win = webview.create_window('ProbeDiLoCo Contributor', url, width=900, height=580, resizable=True)
        webview.start()
        ctrl.stop_worker()
    except Exception:
        opened = False
        if platform.system() == 'Windows':
            import shutil, subprocess
            for exe in (
                shutil.which('msedge'),
                r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
                r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
                shutil.which('chrome'),
                r'C:\Program Files\Google\Chrome\Application\chrome.exe',
            ):
                if exe and os.path.isfile(exe):
                    try:
                        subprocess.Popen([exe, f'--app={url}', '--window-size=920,640'])
                        opened = True
                        break
                    except Exception:
                        pass
        if not opened:
            print(f'[ProbeDiLoCo App] Opening local control panel in browser: {url}', flush=True)
            webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            ctrl.stop_worker()


if __name__ == '__main__':
    main()

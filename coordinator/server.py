"""
ProbeDiLoCo Coordinator (Async DiLoCo Parameter Server + Live Cluster Web Dashboard)

Features:
  - Elastic plug-and-play workers (CUDA Linux/Windows, Apple Silicon MPS)
  - On-demand uint16 data chunk streaming (5-25 MB per lease -> no 10 GB pre-download)
  - Lease + Heartbeat auto-reclaim (worker disconnects never stall or lose data)
  - 32 MB chunked delta uploads (Cloudflare Tunnel 100 MB request limit safe!)
  - Staleness-aware Async DiLoCo Outer Nesterov Momentum + Health Gate (NaN/outlier reject)
  - Public read-only live dashboard (GET /) + Bearer token auth on all worker endpoints
  - Dual-directory atomic checkpointing & metrics backup
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import secrets
import shutil
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.model import ModelConfig, ProbeLLM
from shared.protocol import serialize_state_fp16, unpack_delta
from shared.version import APP_VERSION, MIN_SUPPORTED_VERSION, RELEASES_PAGE, is_version_allowed


# ---------------------------------------------------------------------------
# Memmap Corpus Slicer (reads uint16 .bin shards or synthetic fallback)
# ---------------------------------------------------------------------------
class DataDistributor:
    def __init__(self, data_dir: Path, vocab_size: int = 49152):
        self.data_dir = data_dir
        self.vocab_size = vocab_size
        shards = sorted(data_dir.glob('train_*.bin')) if data_dir.exists() else []
        self.synthetic = len(shards) == 0
        if not self.synthetic:
            self.arrays = [np.memmap(p, dtype=np.uint16, mode='r') for p in shards]
            self.lengths = [len(a) for a in self.arrays]
            self.offsets = np.cumsum([0] + self.lengths)
            self.total_tokens = int(self.offsets[-1])
        else:
            self.arrays = []
            self.total_tokens = 10_000_000_000  # virtual infinite synthetic stream for dry-run tests

    def read_chunk_bytes(self, start: int, num_tokens: int) -> bytes:
        need = num_tokens + 1
        if self.synthetic:
            rng = np.random.default_rng(seed=(start % (2**31)))
            arr = rng.integers(0, self.vocab_size, size=need, dtype=np.uint16)
            return arr.tobytes()

        start = start % self.total_tokens
        out = np.empty(need, dtype=np.uint16)
        written = 0
        pos = start
        while written < need:
            shard_idx = int(np.searchsorted(self.offsets, pos, side='right')) - 1
            local_pos = pos - int(self.offsets[shard_idx])
            avail = self.lengths[shard_idx] - local_pos
            take = min(avail, need - written)
            out[written : written + take] = self.arrays[shard_idx][local_pos : local_pos + take]
            written += take
            pos = (pos + take) % self.total_tokens
        return out.tobytes()


# ---------------------------------------------------------------------------
# Coordinator Core State (Thread-Safe)
# ---------------------------------------------------------------------------
class CoordinatorState:
    def __init__(
        self,
        data_dir: Path,
        work_dir: Path,
        backup_dir: Optional[Path],
        token: str,
        init_ckpt: Optional[Path],
        cfg: ModelConfig,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.9,
        max_staleness: int = 8,
        reference_chunk_tokens: int = 4_000_000,
        min_version: str = MIN_SUPPORTED_VERSION,
    ):
        self.lock = threading.RLock()
        self.token = token
        self.min_version = min_version
        self.work_dir = work_dir
        self.backup_dir = backup_dir
        self.ckpt_dir = work_dir / 'checkpoints'
        self.upload_dir = work_dir / 'uploads'
        self.log_dir = work_dir / 'logs'
        for d in (self.ckpt_dir, self.upload_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)
        if self.backup_dir:
            (self.backup_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
            (self.backup_dir / 'logs').mkdir(parents=True, exist_ok=True)

        self.cfg = cfg
        self.data = DataDistributor(data_dir, vocab_size=cfg.vocab_size)
        self.outer_lr = outer_lr
        self.outer_momentum = outer_momentum
        self.max_staleness = max_staleness
        self.reference_chunk_tokens = reference_chunk_tokens

        # Master model weights (FP32 CPU) + Outer Nesterov velocity
        model = ProbeLLM(cfg)
        self.master_state: dict[str, torch.Tensor] = {
            k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()
        }
        self.velocity: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v) for k, v in self.master_state.items()
        }
        del model

        self.version = 0
        self.total_tokens_trained = 0
        self.next_cursor = 0
        self.recycled_ranges: deque[tuple[int, int]] = deque()

        # Optional init from pretrained checkpoint or resume coordinator state
        self._load_or_init(init_ckpt)

        # Cached FP16 serialized snapshot for fast worker downloads
        self.cached_fp16_bytes: bytes = serialize_state_fp16(self.master_state)
        self.cached_fp16_sha: str = hashlib.sha256(self.cached_fp16_bytes).hexdigest()

        # Live cluster registries
        self.workers: dict[str, dict] = {}
        self.leases: dict[str, dict] = {}
        self.uploads: dict[str, dict] = {}
        self.history: deque[dict] = deque(maxlen=500)
        self.merge_log: deque[dict] = deque(maxlen=50)
        self.started_at = time.time()

        self._load_existing_metrics()

    def _load_or_init(self, init_ckpt: Optional[Path]):
        latest = self.ckpt_dir / 'coordinator_latest.pt'
        if latest.exists():
            print(f'[Coordinator] Resuming from {latest}', flush=True)
            obj = torch.load(latest, map_location='cpu', weights_only=False)
            self.master_state = {k: v.float().cpu() for k, v in obj['master_state'].items()}
            self.velocity = {k: v.float().cpu() for k, v in obj['velocity'].items()}
            self.version = int(obj['version'])
            self.total_tokens_trained = int(obj['total_tokens_trained'])
            self.next_cursor = int(obj['next_cursor'])
            return

        if init_ckpt and init_ckpt.exists():
            print(f'[Coordinator] Initializing weights from {init_ckpt}', flush=True)
            obj = torch.load(init_ckpt, map_location='cpu', weights_only=False)
            st = obj.get('model_fp16') or obj.get('model') or obj
            self.master_state = {k: v.detach().float().cpu().clone() for k, v in st.items()}
            self.velocity = {k: torch.zeros_like(v) for k, v in self.master_state.items()}
            self.total_tokens_trained = int(obj.get('tokens', 0))

    def _load_existing_metrics(self):
        mp = self.log_dir / 'cluster_metrics.jsonl'
        if mp.exists():
            with mp.open() as f:
                for line in f:
                    try:
                        self.history.append(json.loads(line))
                    except Exception:
                        pass

    def save_checkpoint(self):
        with self.lock:
            obj = {
                'version': self.version,
                'total_tokens_trained': self.total_tokens_trained,
                'next_cursor': self.next_cursor,
                'config': self.cfg.to_dict(),
                'master_state': self.master_state,
                'velocity': self.velocity,
                'utc': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
            }
            dst = self.ckpt_dir / 'coordinator_latest.pt'
            tmp = dst.with_suffix('.pt.tmp')
            torch.save(obj, tmp)
            os.replace(tmp, dst)

            if self.backup_dir:
                bdst = self.backup_dir / 'checkpoints' / 'coordinator_latest.pt'
                btmp = bdst.with_suffix('.pt.tmp')
                shutil.copy2(dst, btmp)
                os.replace(btmp, bdst)
                mp = self.log_dir / 'cluster_metrics.jsonl'
                if mp.exists():
                    shutil.copy2(mp, self.backup_dir / 'logs' / 'cluster_metrics.jsonl')

    def reap_stale(self):
        now = time.time()
        with self.lock:
            # Mark offline workers
            for wid, w in self.workers.items():
                if now - w['last_seen'] > 90:
                    w['online'] = False
                    w['tps'] = 0.0

            # Reclaim expired leases
            expired = []
            for lid, lease in self.leases.items():
                wid = lease['worker_id']
                w = self.workers.get(wid)
                worker_dead = (w is None) or (now - w['last_seen'] > 180)
                if worker_dead or now > lease['expires_at']:
                    expired.append(lid)

            for lid in expired:
                lease = self.leases.pop(lid)
                self.recycled_ranges.append((lease['offset'], lease['num_tokens']))
                print(f"[Coordinator] Reclaimed lease {lid[:8]} ({lease['num_tokens']:,} tok) from {lease['worker_id']}", flush=True)

            # Cleanup abandoned uploads (> 15 min)
            abandoned = [uid for uid, u in self.uploads.items() if now - u['created_at'] > 900]
            for uid in abandoned:
                u = self.uploads.pop(uid)
                shutil.rmtree(u['dir'], ignore_errors=True)

    def acquire_lease(self, worker_id: str, target_seconds: int = 240) -> dict:
        with self.lock:
            w = self.workers.get(worker_id)
            if not w:
                raise HTTPException(status_code=404, detail='Worker not registered')

            # Size chunk for ~4 minutes on this worker (clamped 524K ~ 20M tokens, multiple of 2048)
            est_tps = max(float(w.get('est_tps', 5000.0)), 1000.0)
            desired = int(est_tps * target_seconds)
            desired = max(524_288, min(20_971_520, desired))
            desired = (desired // self.cfg.max_seq_len) * self.cfg.max_seq_len

            if self.recycled_ranges:
                offset, num_tokens = self.recycled_ranges.popleft()
            else:
                offset = self.next_cursor
                num_tokens = desired
                self.next_cursor += num_tokens

            lid = uuid.uuid4().hex
            now = time.time()
            lease = {
                'lease_id': lid,
                'worker_id': worker_id,
                'offset': offset,
                'num_tokens': num_tokens,
                'base_version': self.version,
                'created_at': now,
                'expires_at': now + 900,  # 15 min lease (extended by heartbeats)
            }
            self.leases[lid] = lease
            return lease

    def apply_delta(self, lease_id: str, worker_id: str, delta_bytes: bytes, avg_loss: float, tokens_done: int, elapsed_s: float) -> dict:
        # Unpack outside lock (CPU work)
        delta = unpack_delta(delta_bytes)

        # Health Gate: NaN/Inf + Norm Check
        sq_norm = 0.0
        for k, d in delta.items():
            if not torch.isfinite(d).all():
                return {'accepted': False, 'reason': f'Non-finite delta in {k}'}
            sq_norm += float(d.pow(2).sum().item())
        delta_norm = math.sqrt(sq_norm)
        if delta_norm == 0.0 or not math.isfinite(delta_norm):
            return {'accepted': False, 'reason': f'Invalid delta norm {delta_norm}'}
        if delta_norm > 500.0:
            return {'accepted': False, 'reason': f'Outlier delta norm {delta_norm:.1f} > 500'}

        # Soft norm clip for safety
        max_norm = 50.0
        clip_scale = min(1.0, max_norm / delta_norm)

        with self.lock:
            lease = self.leases.pop(lease_id, None)
            if lease is None:
                return {'accepted': False, 'reason': 'Lease expired or unknown'}
            if lease['worker_id'] != worker_id:
                return {'accepted': False, 'reason': 'Worker mismatch'}

            lag = self.version - lease['base_version']
            if lag > self.max_staleness:
                return {
                    'accepted': False,
                    'reason': f'Stale delta (lag={lag} > {self.max_staleness}); please re-sync latest weights',
                    'latest_version': self.version,
                }

            # Staleness-aware + token-proportional scaling
            tok_scale = min(2.0, max(0.2, tokens_done / float(self.reference_chunk_tokens)))
            staleness_decay = 1.0 / (1.0 + 0.5 * lag)
            eff_scale = clip_scale * tok_scale * staleness_decay

            # Outer Nesterov Momentum (DiLoCo)
            mu = self.outer_momentum
            lr = self.outer_lr * eff_scale
            for k, d in delta.items():
                if k not in self.master_state:
                    continue
                g = d * eff_scale
                v = self.velocity[k]
                v.mul_(mu).add_(g)
                # Nesterov step: w <- w - lr * (mu * v + g)
                self.master_state[k].sub_(v.mul(mu).add(g), alpha=lr)

            self.version += 1
            self.total_tokens_trained += tokens_done
            self.cached_fp16_bytes = serialize_state_fp16(self.master_state)
            self.cached_fp16_sha = hashlib.sha256(self.cached_fp16_bytes).hexdigest()

            w = self.workers.get(worker_id)
            wname = w['name'] if w else worker_id
            if w:
                w['tokens_contributed'] = w.get('tokens_contributed', 0) + tokens_done
                w['merges'] = w.get('merges', 0) + 1
                w['last_loss'] = round(avg_loss, 4)
                w['est_tps'] = round(tokens_done / max(elapsed_s, 1.0), 1)
                w['last_seen'] = time.time()

            rec = {
                'version': self.version,
                'tokens': self.total_tokens_trained,
                'loss': round(avg_loss, 5),
                'worker': wname,
                'worker_tokens': tokens_done,
                'lag': lag,
                'delta_norm': round(delta_norm, 3),
                'eff_scale': round(eff_scale, 3),
                'utc': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
            }
            self.history.append(rec)
            self.merge_log.appendleft(rec)
            with (self.log_dir / 'cluster_metrics.jsonl').open('a') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')

            # Periodic checkpoint every 5 merges
            if self.version % 5 == 0:
                self.save_checkpoint()

            print(
                f"[Merge v{self.version:04d}] {wname} +{tokens_done/1e6:.2f}M tok | "
                f"loss={avg_loss:.4f} | lag={lag} | dnorm={delta_norm:.2f} | total={self.total_tokens_trained/1e9:.3f}B",
                flush=True,
            )
            return {
                'accepted': True,
                'version': self.version,
                'total_tokens': self.total_tokens_trained,
                'lag': lag,
            }


# ---------------------------------------------------------------------------
# FastAPI App + Live Cluster Dashboard
# ---------------------------------------------------------------------------
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ProbeDiLoCo — Live Distributed LLM Cluster</title>
<style>
  :root { --bg:#0b0f17; --card:#131a26; --border:#243044; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950; --orange:#f78166; --yellow:#d29922; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--fg); padding:20px; }
  .wrap { max-width: 1120px; margin: 0 auto; display: grid; gap: 16px; }
  .header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; border-bottom:1px solid var(--border); padding-bottom:14px; }
  .title { font-size:20px; font-weight:700; display:flex; align-items:center; gap:10px; }
  .dot { width:10px; height:10px; border-radius:50%; background:var(--green); box-shadow:0 0 10px var(--green); }
  .stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:12px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .label { font-size:12px; color:var(--muted); margin-bottom:6px; }
  .val { font-size:24px; font-weight:700; font-variant-numeric: tabular-nums; }
  .sub { font-size:12px; color:var(--muted); margin-top:4px; }
  .workers { display:grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap:12px; }
  .wcard { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; display:grid; gap:8px; }
  .wtop { display:flex; justify-content:space-between; align-items:center; }
  .badge { font-size:11px; padding:2px 8px; border-radius:999px; font-weight:600; }
  .b-on { background:rgba(63,185,80,.15); color:var(--green); border:1px solid rgba(63,185,80,.35); }
  .b-off { background:rgba(139,148,158,.15); color:var(--muted); border:1px solid var(--border); }
  .b-pause { background:rgba(210,153,34,.15); color:var(--yellow); border:1px solid rgba(210,153,34,.35); }
  .kv { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); }
  .kv span:last-child { color:var(--fg); font-family: ui-monospace, monospace; }
  canvas { width:100%; height:220px; display:block; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:8px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:600; }
  .mono { font-family: ui-monospace, monospace; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="title"><span class="dot"></span> ProbeDiLoCo Distributed Cluster</div>
    <div class="sub" id="updated">연결 중...</div>
  </div>

  <div class="card" style="display:grid;gap:8px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div class="label" style="margin:0;color:#e6edf3;font-weight:600;">⚡ 내 GPU로 연산 참여하기 (OS 보안 경고 없음 · 바탕화면 바로가기 자동 생성)</div>
      <a href="https://github.com/setate/probe-diloco" target="_blank" style="font-size:12px;color:#58a6ff;text-decoration:none;">GitHub 저장소 →</a>
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:8px;font-size:12px;">
      <div style="background:#0b0f17;border:1px solid #243044;border-radius:8px;padding:8px 10px;display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">Windows (CMD/PowerShell): powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/setate/probe-diloco/main/install.ps1 | iex"</span>
        <button onclick="navigator.clipboard.writeText('powershell -ExecutionPolicy Bypass -Command &quot;irm https://raw.githubusercontent.com/setate/probe-diloco/main/install.ps1 | iex&quot;');this.textContent='복사됨!'" style="background:#243044;color:#e6edf3;border:none;border-radius:6px;padding:4px 8px;cursor:pointer;flex-shrink:0;">복사</button>
      </div>
      <div style="background:#0b0f17;border:1px solid #243044;border-radius:8px;padding:8px 10px;display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">macOS / Linux: curl -LsSf https://raw.githubusercontent.com/setate/probe-diloco/main/install.sh | sh</span>
        <button onclick="navigator.clipboard.writeText('curl -LsSf https://raw.githubusercontent.com/setate/probe-diloco/main/install.sh | sh');this.textContent='복사됨!'" style="background:#243044;color:#e6edf3;border:none;border-radius:6px;padding:4px 8px;cursor:pointer;flex-shrink:0;">복사</button>
      </div>
    </div>
  </div>

  <div class="stats">
    <div class="card"><div class="label">클러스터 합산 속도</div><div class="val mono" id="s-tps">0 tok/s</div><div class="sub" id="s-nodes">활성 노드 0대</div></div>
    <div class="card"><div class="label">누적 학습 토큰</div><div class="val mono" id="s-tok">0.000B</div><div class="sub" id="s-ver">마스터 버전 v0</div></div>
    <div class="card"><div class="label">최근 Loss</div><div class="val mono" id="s-loss">-</div><div class="sub" id="s-data">데이터 대기</div></div>
    <div class="card"><div class="label">모델 스펙</div><div class="val mono" id="s-model">201M</div><div class="sub" id="s-leases">진행 중 일감 0개</div></div>
  </div>

  <div class="card">
    <div class="label">실시간 Loss 추이 (Async DiLoCo Merges)</div>
    <canvas id="chart"></canvas>
  </div>

  <div>
    <div class="label" style="margin-bottom:8px;">참여 노드 (실시간)</div>
    <div class="workers" id="workers"></div>
  </div>

  <div class="card">
    <div class="label">최근 가중치 병합 로그</div>
    <table>
      <thead><tr><th>버전</th><th>기여자</th><th>토큰</th><th>Loss</th><th>Lag</th><th>시각 (UTC)</th></tr></thead>
      <tbody id="merges"></tbody>
    </table>
  </div>
</div>
<script>
function drawChart(hist) {
  const c = document.getElementById('chart');
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  c.width = r.width * dpr; c.height = r.height * dpr;
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = r.width, H = r.height, pad = {l:44, r:14, t:12, b:24};
  ctx.clearRect(0, 0, W, H);
  if (!hist.length) {
    ctx.fillStyle = '#8b949e'; ctx.font = '13px sans-serif';
    ctx.fillText('첫 가중치 병합(Merge) 대기 중...', W/2 - 90, H/2);
    return;
  }
  const ys = hist.map(h => h.loss);
  const yMin = Math.max(0, Math.min(...ys) - 0.2), yMax = Math.max(...ys) + 0.2;
  const xMin = hist[0].version, xMax = Math.max(xMin + 1, hist[hist.length-1].version);
  const x2p = x => pad.l + (x - xMin) / (xMax - xMin) * (W - pad.l - pad.r);
  const y2p = y => pad.t + (1 - (y - yMin) / Math.max(yMax - yMin, 1e-6)) * (H - pad.t - pad.b);

  ctx.strokeStyle = '#243044'; ctx.lineWidth = 1; ctx.fillStyle = '#8b949e'; ctx.font = '11px monospace';
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (yMax - yMin) * i / 4, py = y2p(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
    ctx.fillText(yv.toFixed(2), 4, py + 4);
  }
  ctx.beginPath();
  hist.forEach((h, i) => { const px = x2p(h.version), py = y2p(h.loss); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
  ctx.strokeStyle = '#58a6ff'; ctx.lineWidth = 2.2; ctx.stroke();
}

async function poll() {
  try {
    const d = await (await fetch('/api/status')).json();
    document.getElementById('updated').textContent = '실시간 갱신: ' + new Date().toLocaleTimeString();
    document.getElementById('s-tps').textContent = Math.round(d.cluster_tps).toLocaleString() + ' tok/s';
    document.getElementById('s-nodes').textContent = `활성 노드 ${d.active_workers}대 / 등록 ${d.workers.length}대`;
    document.getElementById('s-tok').textContent = (d.total_tokens / 1e9).toFixed(3) + 'B';
    document.getElementById('s-ver').textContent = `마스터 버전 v${d.version}`;
    document.getElementById('s-loss').textContent = d.latest_loss !== null ? d.latest_loss.toFixed(4) : '-';
    document.getElementById('s-data').textContent = d.synthetic_data ? '테스트용 더미 데이터' : `실제 코퍼스 ${(d.corpus_tokens/1e9).toFixed(2)}B`;
    document.getElementById('s-model').textContent = `${(d.model_params/1e6).toFixed(1)}M`;
    document.getElementById('s-leases').textContent = `진행 중 일감 ${d.active_leases}개`;

    const wEl = document.getElementById('workers');
    wEl.innerHTML = d.workers.length ? d.workers.map(w => {
      const cls = !w.online ? 'b-off' : (w.state === 'paused' ? 'b-pause' : 'b-on');
      const st = !w.online ? '오프라인' : (w.state === 'paused' ? '일시정지' : w.state || '학습 중');
      return `<div class="wcard">
        <div class="wtop"><strong>${w.name}</strong><span class="badge ${cls}">${st}</span></div>
        <div class="kv"><span>장치</span><span>${w.device} (${w.vram_gb}GB)</span></div>
        <div class="kv"><span>모드 / 속도</span><span>${w.mode} · ${Math.round(w.tps).toLocaleString()} tok/s</span></div>
        <div class="kv"><span>GPU 사용률 / VRAM</span><span>${w.gpu_util_pct ?? 0}% · ${w.vram_used_gb || 0}GB${w.temp_c ? ` · ${w.temp_c}℃` : ''}</span></div>
        <div class="kv"><span>누적 기여</span><span>${(w.tokens_contributed/1e6).toFixed(1)}M tok (${w.merges}회)</span></div>
      </div>`;
    }).join('') : '<div class="sub">아직 접속한 워커가 없습니다. 앱에서 참여를 시작해 보세요!</div>';

    document.getElementById('merges').innerHTML = d.recent_merges.map(m =>
      `<tr><td class="mono">v${m.version}</td><td>${m.worker}</td><td class="mono">+${(m.worker_tokens/1e6).toFixed(2)}M</td><td class="mono">${m.loss.toFixed(4)}</td><td class="mono">${m.lag}</td><td class="mono">${m.utc}</td></tr>`
    ).join('') || '<tr><td colspan="6" class="sub">아직 병합 기록 없음</td></tr>';

    drawChart(d.history);
  } catch (e) {}
}
poll();
setInterval(poll, 3000);
</script>
</body>
</html>
"""


class RegisterReq(BaseModel):
    worker_id: str
    name: str
    device: str
    vram_gb: float
    mode: str = 'balanced'
    est_tps: float = 5000.0
    app_version: str = '0.0.0'


class HeartbeatReq(BaseModel):
    worker_id: str
    lease_id: Optional[str] = None
    tps: float = 0.0
    temp_c: float = 0.0
    power_w: float = 0.0
    gpu_util_pct: float = 0.0
    vram_used_gb: float = 0.0
    mode: str = 'balanced'
    state: str = 'training'


class LeaseReq(BaseModel):
    worker_id: str
    target_seconds: int = 240


class ReleaseReq(BaseModel):
    worker_id: str
    lease_id: str


class DeltaInitReq(BaseModel):
    worker_id: str
    lease_id: str
    total_chunks: int
    total_bytes: int
    sha256: str
    avg_loss: float
    tokens_done: int
    elapsed_s: float


def create_app(state: CoordinatorState) -> FastAPI:
    app = FastAPI(title='ProbeDiLoCo Coordinator')

    def check_auth(authorization: Optional[str]):
        if not state.token:
            return
        if not authorization or not authorization.startswith('Bearer '):
            raise HTTPException(status_code=401, detail='Missing Bearer token')
        got = authorization[7:].strip()
        if not secrets.compare_digest(got, state.token):
            raise HTTPException(status_code=403, detail='Invalid token')

    def check_version(client_ver: Optional[str]):
        ver = (client_ver or '0.0.0').strip()
        if not is_version_allowed(ver, state.min_version):
            raise HTTPException(
                status_code=426,
                detail=f'구버전 앱(v{ver})은 기여할 수 없습니다. 최소 v{state.min_version} 이상으로 업데이트해 주세요. ({RELEASES_PAGE})',
            )

    @app.get('/api/version')
    def api_version():
        return {
            'server_version': APP_VERSION,
            'min_version': state.min_version,
            'release_url': RELEASES_PAGE,
        }

    @app.on_event('startup')
    async def _reaper_loop():
        async def loop():
            while True:
                await asyncio.sleep(30)
                state.reap_stale()
        asyncio.create_task(loop())

    @app.get('/', response_class=HTMLResponse)
    def dashboard():
        return DASHBOARD_HTML

    @app.get('/install.ps1')
    def serve_install_ps1():
        p = Path(__file__).resolve().parent.parent / 'install.ps1'
        return Response(content=p.read_bytes(), media_type='text/plain; charset=ascii')

    @app.get('/install.sh')
    def serve_install_sh():
        p = Path(__file__).resolve().parent.parent / 'install.sh'
        return Response(content=p.read_bytes(), media_type='text/plain; charset=utf-8')

    @app.get('/api/status')
    def api_status():
        with state.lock:
            workers = sorted(state.workers.values(), key=lambda x: (-int(x.get('online', False)), -x.get('tokens_contributed', 0)))
            active = [w for w in workers if w.get('online') and w.get('state') != 'paused']
            cluster_tps = sum(float(w.get('tps', 0.0)) for w in active)
            latest_loss = state.history[-1]['loss'] if state.history else None
            return {
                'version': state.version,
                'total_tokens': state.total_tokens_trained,
                'cluster_tps': cluster_tps,
                'active_workers': len(active),
                'active_leases': len(state.leases),
                'latest_loss': latest_loss,
                'synthetic_data': state.data.synthetic,
                'corpus_tokens': state.data.total_tokens,
                'model_params': sum(v.numel() for v in state.master_state.values()),
                'workers': workers,
                'history': list(state.history),
                'recent_merges': list(state.merge_log)[:20],
            }

    @app.post('/api/worker/register')
    def register_worker(
        req: RegisterReq,
        authorization: Optional[str] = Header(None),
        x_client_version: Optional[str] = Header(None),
    ):
        check_auth(authorization)
        ver = req.app_version if req.app_version != '0.0.0' else (x_client_version or '0.0.0')
        check_version(ver)
        with state.lock:
            prev = state.workers.get(req.worker_id, {})
            state.workers[req.worker_id] = {
                'worker_id': req.worker_id,
                'name': req.name,
                'device': req.device,
                'vram_gb': round(req.vram_gb, 1),
                'mode': req.mode,
                'app_version': ver,
                'est_tps': req.est_tps,
                'tps': 0.0,
                'temp_c': 0.0,
                'power_w': 0.0,
                'vram_used_gb': 0.0,
                'state': 'ready',
                'online': True,
                'tokens_contributed': prev.get('tokens_contributed', 0),
                'merges': prev.get('merges', 0),
                'last_seen': time.time(),
            }
            return {'ok': True, 'version': state.version, 'min_version': state.min_version, 'config': state.cfg.to_dict()}

    @app.post('/api/worker/heartbeat')
    def worker_heartbeat(req: HeartbeatReq, authorization: Optional[str] = Header(None)):
        check_auth(authorization)
        with state.lock:
            w = state.workers.get(req.worker_id)
            if not w:
                raise HTTPException(status_code=404, detail='Worker not registered')
            now = time.time()
            w['last_seen'] = now
            w['online'] = True
            w['tps'] = req.tps
            w['temp_c'] = round(req.temp_c, 1)
            w['power_w'] = round(req.power_w, 1)
            w['gpu_util_pct'] = round(req.gpu_util_pct, 1)
            w['vram_used_gb'] = round(req.vram_used_gb, 2)
            w['mode'] = req.mode
            w['state'] = req.state
            if req.lease_id and req.lease_id in state.leases:
                state.leases[req.lease_id]['expires_at'] = now + 900
            return {'ok': True, 'latest_version': state.version}

    @app.get('/api/model/latest')
    def download_latest_model(authorization: Optional[str] = Header(None)):
        check_auth(authorization)
        with state.lock:
            data = state.cached_fp16_bytes
            ver = state.version
            sha = state.cached_fp16_sha
            cfg_json = json.dumps(state.cfg.to_dict())

        def iter_bytes():
            step = 4 * 1024 * 1024
            for i in range(0, len(data), step):
                yield data[i : i + step]

        return StreamingResponse(
            iter_bytes(),
            media_type='application/octet-stream',
            headers={
                'X-Model-Version': str(ver),
                'X-Model-Sha256': sha,
                'X-Model-Config': cfg_json,
                'Content-Length': str(len(data)),
            },
        )

    @app.post('/api/lease/acquire')
    def acquire_lease(
        req: LeaseReq,
        authorization: Optional[str] = Header(None),
        x_client_version: Optional[str] = Header(None),
    ):
        check_auth(authorization)
        check_version(x_client_version)
        return state.acquire_lease(req.worker_id, req.target_seconds)

    @app.get('/api/data/chunk/{lease_id}')
    def get_data_chunk(lease_id: str, authorization: Optional[str] = Header(None)):
        check_auth(authorization)
        with state.lock:
            lease = state.leases.get(lease_id)
            if not lease:
                raise HTTPException(status_code=404, detail='Lease not found')
            offset = lease['offset']
            num_tokens = lease['num_tokens']
        raw = state.data.read_chunk_bytes(offset, num_tokens)
        return Response(content=raw, media_type='application/octet-stream')

    @app.post('/api/lease/release')
    def release_lease(req: ReleaseReq, authorization: Optional[str] = Header(None)):
        check_auth(authorization)
        with state.lock:
            lease = state.leases.pop(req.lease_id, None)
            if lease and lease['worker_id'] == req.worker_id:
                state.recycled_ranges.append((lease['offset'], lease['num_tokens']))
            w = state.workers.get(req.worker_id)
            if w:
                w['state'] = 'paused'
                w['tps'] = 0.0
        return {'ok': True}

    @app.post('/api/delta/init')
    def delta_init(
        req: DeltaInitReq,
        authorization: Optional[str] = Header(None),
        x_client_version: Optional[str] = Header(None),
    ):
        check_auth(authorization)
        check_version(x_client_version)
        if req.total_bytes > 1024 * 1024 * 1024:
            raise HTTPException(status_code=413, detail='Delta too large')
        uid = uuid.uuid4().hex
        udir = state.upload_dir / uid
        udir.mkdir(parents=True, exist_ok=True)
        with state.lock:
            state.uploads[uid] = {
                'dir': udir,
                'req': req.model_dump(),
                'received': set(),
                'created_at': time.time(),
            }
        return {'upload_id': uid}

    @app.post('/api/delta/chunk/{upload_id}/{chunk_idx}')
    async def delta_chunk(upload_id: str, chunk_idx: int, request: Request, authorization: Optional[str] = Header(None)):
        check_auth(authorization)
        with state.lock:
            u = state.uploads.get(upload_id)
            if not u:
                raise HTTPException(status_code=404, detail='Upload not found')
            udir = u['dir']
        body = await request.body()
        if len(body) > 64 * 1024 * 1024:
            raise HTTPException(status_code=413, detail='Single chunk exceeds 64 MB')
        (udir / f'part_{chunk_idx:04d}.bin').write_bytes(body)
        with state.lock:
            if upload_id in state.uploads:
                state.uploads[upload_id]['received'].add(chunk_idx)
        return {'ok': True, 'chunk_idx': chunk_idx, 'bytes': len(body)}

    @app.post('/api/delta/commit/{upload_id}')
    def delta_commit(upload_id: str, authorization: Optional[str] = Header(None)):
        check_auth(authorization)
        with state.lock:
            u = state.uploads.pop(upload_id, None)
        if not u:
            raise HTTPException(status_code=404, detail='Upload not found')
        udir: Path = u['dir']
        meta = u['req']
        try:
            parts = []
            for i in range(meta['total_chunks']):
                p = udir / f'part_{i:04d}.bin'
                if not p.exists():
                    raise HTTPException(status_code=400, detail=f'Missing chunk {i}')
                parts.append(p.read_bytes())
            full_bytes = b''.join(parts)
            got_sha = hashlib.sha256(full_bytes).hexdigest()
            if got_sha != meta['sha256']:
                raise HTTPException(status_code=400, detail='SHA-256 mismatch')
            return state.apply_delta(
                lease_id=meta['lease_id'],
                worker_id=meta['worker_id'],
                delta_bytes=full_bytes,
                avg_loss=meta['avg_loss'],
                tokens_done=meta['tokens_done'],
                elapsed_s=meta['elapsed_s'],
            )
        finally:
            shutil.rmtree(udir, ignore_errors=True)

    return app


def main():
    parser = argparse.ArgumentParser(description='ProbeDiLoCo Coordinator Server')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8800)
    parser.add_argument('--data-dir', type=Path, default=Path('./data'))
    parser.add_argument('--work-dir', type=Path, default=Path('./work'))
    parser.add_argument('--backup-dir', type=Path, default=None)
    parser.add_argument('--init-ckpt', type=Path, default=None)
    parser.add_argument('--token', type=str, default=os.environ.get('DILOCO_TOKEN', ''))
    parser.add_argument('--min-version', type=str, default=os.environ.get('DILOCO_MIN_VERSION', MIN_SUPPORTED_VERSION))
    parser.add_argument('--small-test', action='store_true', help='Use tiny 12M test config for fast end-to-end verification')
    args = parser.parse_args()

    if not args.token:
        args.token = secrets.token_urlsafe(24)
        print(f'[Coordinator] Generated one-time worker token: {args.token}', flush=True)

    cfg = (
        ModelConfig(vocab_size=49152, d_model=256, n_layers=6, n_heads=4, n_kv_heads=2, ffn_hidden=768, max_seq_len=512)
        if args.small_test
        else ModelConfig()
    )

    state = CoordinatorState(
        data_dir=args.data_dir,
        work_dir=args.work_dir,
        backup_dir=args.backup_dir,
        token=args.token,
        init_ckpt=args.init_ckpt,
        cfg=cfg,
        min_version=args.min_version,
    )
    app = create_app(state)
    print(f'[Coordinator] Listening on http://{args.host}:{args.port} (Dashboard: public read-only)', flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')


if __name__ == '__main__':
    main()

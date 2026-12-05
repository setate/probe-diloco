"""
ProbeDiLoCo Cross-Platform Contributor Worker Engine (macOS MPS / Windows & Linux CUDA)

Features:
  - Plug-and-play connection to Coordinator (LAN or external HTTPS / Cloudflare Tunnel)
  - On-demand data chunk streaming (no 10 GB pre-download)
  - Smart 3-tier VRAM optimizer + Auto-OOM fallback (none -> selective -> full checkpointing)
  - Contributor GPU Guard (quiet / balanced / turbo, thermal cap, battery pause, other-app yield)
  - 32 MB chunked INT8/FP16 delta uploads with automatic retry (Cloudflare 100 MB safe)
  - Clean local status & control interface for the Desktop App
"""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import signal
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

import httpx
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.model import ModelConfig, ProbeLLM
from shared.protocol import UPLOAD_CHUNK_BYTES, deserialize_state, pack_delta
from shared.version import APP_VERSION
from worker.gpu_guard import GPUGuard, GuardPolicy, apply_preset, detect_hardware


def clear_device_cache(backend: str):
    gc.collect()
    if backend == 'cuda':
        torch.cuda.empty_cache()
    elif backend == 'mps':
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def sync_device(backend: str):
    if backend == 'cuda':
        torch.cuda.synchronize()
    elif backend == 'mps':
        torch.mps.synchronize()


class DiLoCoWorker:
    def __init__(
        self,
        server_url: str,
        token: str,
        node_name: str,
        policy: GuardPolicy,
        quant: str = 'int8',
        inner_lr: float = 3e-4,
        target_round_sec: int = 240,
        on_log: Optional[Callable[[str], None]] = None,
    ):
        self.server_url = server_url.rstrip('/')
        self.token = token
        self.node_name = node_name
        self.policy = policy
        self.quant = quant
        self.inner_lr = inner_lr
        self.target_round_sec = target_round_sec
        self.on_log = on_log

        self.hw = detect_hardware()
        self.guard = GPUGuard(self.hw, self.policy)
        self.worker_id = f"{platform.system().lower()}-{socket.gethostname()}-{uuid.uuid4().hex[:6]}"

        self.stop_event = threading.Event()
        self.user_paused = threading.Event()
        self.lock = threading.RLock()

        # Live runtime stats for Desktop App UI
        self.state_str = 'idle'
        self.status_msg = '대기 중'
        self.current_version = 0
        self.current_tps = 0.0
        self.current_loss = 0.0
        self.tokens_contributed = 0
        self.merges_done = 0
        self.active_lease_id: Optional[str] = None
        self.active_bs = 0
        self.active_ckpt_mode = 'none'
        self.round_progress = 0.0  # 0.0 ~ 1.0

        self._headers = {'X-Client-Version': APP_VERSION}
        if self.token:
            self._headers['Authorization'] = f'Bearer {self.token}'
        self._client = httpx.Client(base_url=self.server_url, headers=self._headers, timeout=httpx.Timeout(120.0, connect=15.0))

    def log(self, msg: str):
        ts = time.strftime('%H:%M:%S')
        line = f'[{ts}] {msg}'
        print(line, flush=True)
        if self.on_log:
            try:
                self.on_log(line)
            except Exception:
                pass

    def snapshot_status(self) -> dict:
        self.guard.poll()
        return {
            'worker_id': self.worker_id,
            'node_name': self.node_name,
            'state': self.state_str,
            'status_msg': self.status_msg,
            'backend': self.hw['backend'],
            'gpu_name': self.hw['name'],
            'vram_total_gb': self.hw['vram_gb'],
            'vram_used_gb': round(self.guard.vram_used_gb, 2),
            'gpu_util_pct': round(self.guard.gpu_util_pct, 1),
            'temp_c': round(self.guard.temp_c, 1),
            'power_w': round(self.guard.power_w, 1),
            'on_battery': self.guard.on_battery,
            'mode': self.policy.mode,
            'target_temp_c': self.policy.target_temp_c,
            'max_vram_gb': self.policy.max_vram_gb,
            'pause_on_battery': self.policy.pause_on_battery,
            'yield_to_other_apps': self.policy.yield_to_other_apps,
            'tps': round(self.current_tps, 1),
            'loss': round(self.current_loss, 4),
            'version': self.current_version,
            'tokens_contributed': self.tokens_contributed,
            'merges_done': self.merges_done,
            'micro_batch': self.active_bs,
            'ckpt_mode': self.active_ckpt_mode,
            'round_progress': round(self.round_progress, 3),
            'paused': self.user_paused.is_set() or bool(self.guard.pause_reason),
            'pause_reason': '사용자 일시정지' if self.user_paused.is_set() else self.guard.pause_reason,
        }

    def _heartbeat_loop(self):
        while not self.stop_event.wait(20.0):
            try:
                self.guard.poll()
                st = 'paused' if (self.user_paused.is_set() or self.guard.pause_reason) else self.state_str
                self._client.post(
                    '/api/worker/heartbeat',
                    json={
                        'worker_id': self.worker_id,
                        'lease_id': self.active_lease_id,
                        'tps': 0.0 if st == 'paused' else self.current_tps,
                        'temp_c': self.guard.temp_c,
                        'power_w': self.guard.power_w,
                        'gpu_util_pct': self.guard.gpu_util_pct,
                        'vram_used_gb': self.guard.vram_used_gb,
                        'mode': self.policy.mode,
                        'state': st,
                    },
                    timeout=10.0,
                )
            except Exception:
                pass

    def _release_active_lease(self):
        lid = self.active_lease_id
        self.active_lease_id = None
        if lid:
            try:
                self._client.post('/api/lease/release', json={'worker_id': self.worker_id, 'lease_id': lid}, timeout=10.0)
                self.log(f'진행 중 일감({lid[:8]}) 코디네이터에 안전 반납 완료')
            except Exception:
                pass

    def _download_model(self) -> tuple[int, ModelConfig, dict[str, torch.Tensor]]:
        self.state_str = 'syncing'
        self.status_msg = '최신 마스터 모델 다운로드 중...'
        with self._client.stream('GET', '/api/model/latest', timeout=300.0) as resp:
            resp.raise_for_status()
            ver = int(resp.headers['X-Model-Version'])
            cfg = ModelConfig(**json.loads(resp.headers['X-Model-Config']))
            chunks = []
            for b in resp.iter_bytes(chunk_size=4 * 1024 * 1024):
                if self.stop_event.is_set():
                    raise InterruptedError('Stopped during download')
                chunks.append(b)
            raw = b''.join(chunks)
        state = deserialize_state(raw)
        self.current_version = ver
        self.log(f'마스터 모델 v{ver} 다운로드 완료 ({len(raw)/1e6:.1f} MB)')
        return ver, cfg, state

    def _upload_delta_chunked(
        self,
        lease_id: str,
        delta_bytes: bytes,
        avg_loss: float,
        tokens_done: int,
        elapsed_s: float,
    ) -> dict:
        self.state_str = 'uploading'
        total_bytes = len(delta_bytes)
        total_chunks = max(1, math.ceil(total_bytes / UPLOAD_CHUNK_BYTES))
        sha = hashlib.sha256(delta_bytes).hexdigest()

        self.status_msg = f'변화량 업로드 중 ({total_bytes/1e6:.1f} MB, {total_chunks}분할)...'
        r = self._client.post(
            '/api/delta/init',
            json={
                'worker_id': self.worker_id,
                'lease_id': lease_id,
                'total_chunks': total_chunks,
                'total_bytes': total_bytes,
                'sha256': sha,
                'avg_loss': avg_loss,
                'tokens_done': tokens_done,
                'elapsed_s': elapsed_s,
            },
        )
        r.raise_for_status()
        uid = r.json()['upload_id']

        for idx in range(total_chunks):
            part = delta_bytes[idx * UPLOAD_CHUNK_BYTES : (idx + 1) * UPLOAD_CHUNK_BYTES]
            # Retry each 32 MB chunk up to 3 times (Cloudflare / Wi-Fi resilience)
            for attempt in range(3):
                try:
                    cr = self._client.post(f'/api/delta/chunk/{uid}/{idx}', content=part, timeout=120.0)
                    cr.raise_for_status()
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    self.log(f'청크 {idx+1}/{total_chunks} 재전송 중 ({e})')
                    time.sleep(2.0)

        res = self._client.post(f'/api/delta/commit/{uid}', timeout=180.0)
        res.raise_for_status()
        return res.json()

    def _train_on_chunk(
        self,
        model: ProbeLLM,
        device: torch.device,
        token_arr: np.ndarray,
        seq_len: int,
        target_batch_tokens: int = 32768,
    ) -> tuple[float, int, float]:
        backend = self.hw['backend']
        bs, ckpt_mode = self.guard.recommend_training_profile()
        model.set_grad_checkpointing(ckpt_mode)
        self.active_bs = bs
        self.active_ckpt_mode = ckpt_mode

        use_amp = backend in ('cuda', 'mps')
        amp_dtype = torch.float16
        use_scaler = (backend == 'cuda')

        # Enforce CUDA per-process memory fraction if requested
        if backend == 'cuda':
            frac = min(0.95, max(0.25, self.guard.effective_vram_budget_gb() / max(self.hw['vram_gb'], 1.0)))
            try:
                torch.cuda.set_per_process_memory_fraction(frac, 0)
            except Exception:
                pass

        decay_p = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        nodecay_p = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        optimizer = torch.optim.AdamW(
            [
                {'params': decay_p, 'weight_decay': 0.1},
                {'params': nodecay_p, 'weight_decay': 0.0},
            ],
            lr=self.inner_lr,
            betas=(0.9, 0.95),
            fused=(backend == 'cuda'),
        )
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler) if use_scaler else None

        model.train()
        total_avail = len(token_arr) - 1
        pos = 0
        losses = []
        tokens_done = 0
        t_start = time.perf_counter()

        while pos + seq_len + 1 <= total_avail and not self.stop_event.is_set():
            # Pause check (user pause / battery / thermal / other GPU app)
            paused, reason = self.guard.should_pause()
            if self.user_paused.is_set() or paused:
                self.state_str = 'paused'
                self.current_tps = 0.0
                self.status_msg = '사용자 일시정지' if self.user_paused.is_set() else reason
                if self.guard.yield_pause:
                    clear_device_cache(backend)
                while (self.user_paused.is_set() or self.guard.should_pause()[0]) and not self.stop_event.is_set():
                    time.sleep(2.0)
                if self.stop_event.is_set():
                    break
                self.state_str = 'training'
                self.status_msg = f'학습 중 (v{self.current_version})'

            accum_steps = max(1, target_batch_tokens // (bs * seq_len))
            t_step0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            step_tokens = 0
            step_loss = 0.0

            try:
                for _ in range(accum_steps):
                    if pos + bs * seq_len + 1 > total_avail:
                        break
                    chunk = token_arr[pos : pos + bs * seq_len + 1].astype(np.int64)
                    pos += bs * seq_len
                    x = torch.from_numpy(chunk[:-1].reshape(bs, seq_len)).to(device, non_blocking=True)
                    y = torch.from_numpy(chunk[1:].reshape(bs, seq_len)).to(device, non_blocking=True)

                    if use_amp:
                        with torch.amp.autocast(backend, dtype=amp_dtype):
                            _, loss = model(x, y)
                    else:
                        _, loss = model(x, y)

                    scaled_loss = loss / accum_steps
                    if use_scaler and scaler is not None:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    step_loss += float(loss.detach().item())
                    step_tokens += bs * seq_len

                if step_tokens == 0:
                    break

                if use_scaler and scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                sync_device(backend)
                dt = time.perf_counter() - t_step0
                avg_step_loss = step_loss / max(1, step_tokens // (bs * seq_len))
                losses.append(avg_step_loss)
                tokens_done += step_tokens
                self.current_loss = avg_step_loss
                self.current_tps = step_tokens / max(dt, 1e-6)
                self.round_progress = min(1.0, pos / max(total_avail, 1))

                # Smooth contributor pacing (quiet/balanced duty cycle + thermal cap)
                sleep_s = self.guard.compute_step_sleep(dt)
                if sleep_s > 0.01:
                    time.sleep(sleep_s)

            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    optimizer.zero_grad(set_to_none=True)
                    clear_device_cache(backend)
                    if ckpt_mode == 'none':
                        ckpt_mode = 'selective'
                    elif ckpt_mode == 'selective':
                        ckpt_mode = 'full'
                    elif bs > 1:
                        bs = max(1, bs // 2)
                    else:
                        raise
                    model.set_grad_checkpointing(ckpt_mode)
                    self.active_bs = bs
                    self.active_ckpt_mode = ckpt_mode
                    self.log(f'[Auto-OOM 복구] bs={bs}, ckpt={ckpt_mode} 로 자동 하향 후 계속 진행')
                else:
                    raise

        elapsed = time.perf_counter() - t_start
        avg_loss = sum(losses) / max(len(losses), 1)
        del optimizer
        clear_device_cache(backend)
        return avg_loss, tokens_done, elapsed

    def run_forever(self):
        device = torch.device(self.hw['device_str'])
        self.log(f"워커 시작: {self.node_name} | {self.hw['name']} ({self.hw['backend']}, {self.hw['vram_gb']} GB) | 모드={self.policy.mode}")

        # Initial speed guess
        est_tps = 20000.0 if self.hw['backend'] == 'cuda' else (6000.0 if self.hw['backend'] == 'mps' else 800.0)
        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb_thread.start()

        model: Optional[ProbeLLM] = None
        local_version = -1

        try:
            # Register with Coordinator
            self.state_str = 'connecting'
            self.status_msg = '코디네이터 접속 중...'
            r = self._client.post(
                '/api/worker/register',
                json={
                    'worker_id': self.worker_id,
                    'name': self.node_name,
                    'device': self.hw['name'],
                    'vram_gb': self.hw['vram_gb'],
                    'mode': self.policy.mode,
                    'est_tps': est_tps,
                    'app_version': APP_VERSION,
                },
            )
            if r.status_code == 426:
                detail = r.json().get('detail', '업데이트가 필요합니다.')
                self.state_str = 'upgrade_required'
                self.status_msg = f'업데이트 필요 (현재 v{APP_VERSION})'
                self.log(f'[버전 차단 426] {detail}')
                return
            r.raise_for_status()
            self.log(f'코디네이터 연결 성공 ({self.server_url})')

            while not self.stop_event.is_set():
                try:
                    # Wait if paused before acquiring new work
                    if self.user_paused.is_set() or self.guard.should_pause()[0]:
                        self.state_str = 'paused'
                        self.current_tps = 0.0
                        self.status_msg = '사용자 일시정지' if self.user_paused.is_set() else self.guard.pause_reason
                        time.sleep(2.0)
                        continue

                    # 1. Sync latest master weights
                    ver, cfg, master_fp16 = self._download_model()
                    if model is None:
                        model = ProbeLLM(cfg).to(device)
                    model.load_state_dict({k: v.float() for k, v in master_fp16.items()})
                    local_version = ver

                    # Keep clean CPU copy of starting weights to compute exact delta
                    base_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

                    # 2. Acquire non-overlapping data chunk lease
                    self.state_str = 'fetching_data'
                    self.status_msg = '데이터 조각 수령 중...'
                    lr = self._client.post(
                        '/api/lease/acquire',
                        json={'worker_id': self.worker_id, 'target_seconds': self.target_round_sec},
                    )
                    lr.raise_for_status()
                    lease = lr.json()
                    self.active_lease_id = lease['lease_id']

                    dr = self._client.get(f"/api/data/chunk/{lease['lease_id']}", timeout=120.0)
                    dr.raise_for_status()
                    token_arr = np.frombuffer(dr.content, dtype=np.uint16).copy()
                    self.log(f"일감 수령: {lease['num_tokens']/1e6:.2f}M 토큰 (v{local_version}, {len(dr.content)/1e6:.1f} MB)")

                    # 3. Local DiLoCo inner training loop
                    self.state_str = 'training'
                    self.status_msg = f'학습 중 (v{local_version})'
                    self.round_progress = 0.0
                    avg_loss, tokens_done, elapsed_s = self._train_on_chunk(model, device, token_arr, cfg.max_seq_len)

                    if self.stop_event.is_set() or tokens_done == 0:
                        self._release_active_lease()
                        break

                    # 4. Compute & upload pseudo-gradient delta (32 MB chunks)
                    self.status_msg = '가중치 변화량(Δ) 압축 중...'
                    delta_bytes = pack_delta(base_state, model.state_dict(), quant=self.quant)
                    res = self._upload_delta_chunked(
                        lease_id=lease['lease_id'],
                        delta_bytes=delta_bytes,
                        avg_loss=avg_loss,
                        tokens_done=tokens_done,
                        elapsed_s=elapsed_s,
                    )
                    self.active_lease_id = None

                    if res.get('accepted'):
                        self.tokens_contributed += tokens_done
                        self.merges_done += 1
                        self.current_version = res['version']
                        self.log(
                            f"병합 성공! -> v{res['version']} | +{tokens_done/1e6:.2f}M tok | "
                            f"loss={avg_loss:.4f} | lag={res.get('lag', 0)}"
                        )
                    else:
                        self.log(f"병합 보류: {res.get('reason')} (최신 모델 재동기화)")

                except InterruptedError:
                    break
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 426:
                        self._release_active_lease()
                        self.state_str = 'upgrade_required'
                        self.status_msg = f'구버전 차단됨 (현재 v{APP_VERSION} -> 업데이트 필요)'
                        self.log(f'[버전 차단 426] {e.response.text}')
                        break
                    self._release_active_lease()
                    self.state_str = 'reconnecting'
                    self.current_tps = 0.0
                    self.status_msg = f'재접속 대기 중 (HTTP {e.response.status_code})'
                    self.log(f'[오류] {e} -> 10초 후 재시도')
                    if self.stop_event.wait(10.0):
                        break
                except Exception as e:
                    self._release_active_lease()
                    self.state_str = 'reconnecting'
                    self.current_tps = 0.0
                    self.status_msg = f'재접속 대기 중 ({type(e).__name__})'
                    self.log(f'[오류] {e} -> 10초 후 재시도')
                    if self.stop_event.wait(10.0):
                        break
        finally:
            self._release_active_lease()
            self.state_str = 'stopped'
            self.current_tps = 0.0
            self.status_msg = '종료됨 (VRAM 반환 완료)'
            if model is not None:
                del model
            clear_device_cache(self.hw['backend'])
            self._client.close()
            self.log('워커 안전 종료 및 GPU 메모리 100% 반환 완료')

    def stop(self):
        self.stop_event.set()


def main():
    parser = argparse.ArgumentParser(description='ProbeDiLoCo Contributor Worker')
    parser.add_argument('--server', required=True, help='Coordinator URL (e.g. https://train.example.com or http://192.168.0.10:8800)')
    parser.add_argument('--token', default=os.environ.get('DILOCO_TOKEN', ''), help='Contributor auth token')
    parser.add_argument('--name', default=socket.gethostname(), help='Display name on cluster dashboard')
    parser.add_argument('--mode', choices=['quiet', 'balanced', 'turbo'], default='balanced')
    parser.add_argument('--max-vram-gb', type=float, default=0.0)
    parser.add_argument('--max-temp', type=float, default=0.0)
    parser.add_argument('--no-battery-pause', action='store_true')
    parser.add_argument('--no-app-yield', action='store_true')
    parser.add_argument('--quant', choices=['int8', 'fp16'], default='int8')
    parser.add_argument('--round-sec', type=int, default=240)
    args = parser.parse_args()

    policy = GuardPolicy()
    apply_preset(policy, args.mode)
    if args.max_vram_gb > 0:
        policy.max_vram_gb = args.max_vram_gb
    if args.max_temp > 0:
        policy.target_temp_c = args.max_temp
        policy.emergency_temp_c = max(args.max_temp + 6.0, 80.0)
    if args.no_battery_pause:
        policy.pause_on_battery = False
    if args.no_app_yield:
        policy.yield_to_other_apps = False

    worker = DiLoCoWorker(
        server_url=args.server,
        token=args.token,
        node_name=args.name,
        policy=policy,
        quant=args.quant,
        target_round_sec=args.round_sec,
    )

    def handle_sig(sig, frame):
        worker.log('종료 신호 감지 -> 일감 반납 후 정리 중...')
        worker.stop()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)
    worker.run_forever()


if __name__ == '__main__':
    main()

"""
Contributor-Side GPU Protection & Telemetry Manager (macOS / Windows / Linux)
- 3 preset modes: quiet / balanced / turbo
- Smooth dynamic thermal throttling + emergency cooldown
- Automatic pause on laptop battery (Win32 API / macOS pmset / Linux sysfs)
- Automatic VRAM yield when games or creative apps start using NVIDIA GPU
"""

from dataclasses import dataclass
import ctypes
import os
import platform
import re
import subprocess
import time
from typing import Optional
import torch


@dataclass
class GuardPolicy:
    mode: str = 'balanced'          # quiet | balanced | turbo
    duty_cycle: float = 0.80        # 0.2 ~ 1.0 (fraction of time spent computing)
    vram_fraction: float = 0.75     # max fraction of total VRAM allowed
    max_vram_gb: float = 0.0        # explicit cap in GB (0 = use vram_fraction)
    target_temp_c: float = 78.0     # smoothly throttle above this temp
    emergency_temp_c: float = 85.0  # full pause until target_temp_c - 6
    pause_on_battery: bool = True
    yield_to_other_apps: bool = True
    other_app_vram_mb: int = 1200   # yield if external GPU processes use >= 1.2 GB


PRESETS: dict[str, dict] = {
    'quiet': {
        'duty_cycle': 0.50,
        'vram_fraction': 0.50,
        'target_temp_c': 70.0,
        'emergency_temp_c': 80.0,
    },
    'balanced': {
        'duty_cycle': 0.80,
        'vram_fraction': 0.75,
        'target_temp_c': 78.0,
        'emergency_temp_c': 85.0,
    },
    'turbo': {
        'duty_cycle': 1.00,
        'vram_fraction': 0.90,
        'target_temp_c': 83.0,
        'emergency_temp_c': 88.0,
    },
}


def apply_preset(policy: GuardPolicy, mode: str):
    if mode in PRESETS:
        p = PRESETS[mode]
        policy.mode = mode
        policy.duty_cycle = p['duty_cycle']
        policy.vram_fraction = p['vram_fraction']
        policy.target_temp_c = p['target_temp_c']
        policy.emergency_temp_c = p['emergency_temp_c']


def is_on_battery() -> bool:
    sys_name = platform.system()
    try:
        if sys_name == 'Darwin':
            out = subprocess.check_output(['pmset', '-g', 'batt'], text=True, timeout=2)
            return 'Battery Power' in out
        elif sys_name == 'Windows':
            class SYSTEM_POWER_STATUS(ctypes.Structure):
                _fields_ = [
                    ('ACLineStatus', ctypes.c_byte),
                    ('BatteryFlag', ctypes.c_byte),
                    ('BatteryLifePercent', ctypes.c_byte),
                    ('SystemStatusFlag', ctypes.c_byte),
                    ('BatteryLifeTime', ctypes.c_ulong),
                    ('BatteryFullLifeTime', ctypes.c_ulong),
                ]
            st = SYSTEM_POWER_STATUS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
                # ACLineStatus: 0 = Offline (Battery), 1 = Online (AC), 255 = Unknown
                return st.ACLineStatus == 0
        elif sys_name == 'Linux':
            base = '/sys/class/power_supply'
            if os.path.isdir(base):
                ac_found = False
                for name in os.listdir(base):
                    tpath = os.path.join(base, name, 'type')
                    opath = os.path.join(base, name, 'online')
                    if os.path.exists(tpath) and os.path.exists(opath):
                        if open(tpath).read().strip() == 'Mains':
                            ac_found = True
                            if open(opath).read().strip() == '1':
                                return False
                if ac_found:
                    return True
    except Exception:
        pass
    return False


def detect_hardware() -> dict:
    if torch.cuda.is_available():
        idx = 0
        props = torch.cuda.get_device_properties(idx)
        return {
            'backend': 'cuda',
            'device_str': 'cuda:0',
            'name': props.name,
            'vram_gb': round(props.total_memory / (1024 ** 3), 2),
            'compute_cap': f'{props.major}.{props.minor}',
        }
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        total_gb = 16.0
        try:
            out = subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=2).strip()
            total_gb = round(int(out) / (1024 ** 3), 2)
        except Exception:
            pass
        chip = 'Apple Silicon'
        try:
            chip = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True, timeout=2).strip()
        except Exception:
            pass
        # macOS unified memory: conservatively treat 65% as GPU-allocatable budget
        return {
            'backend': 'mps',
            'device_str': 'mps',
            'name': chip,
            'vram_gb': round(total_gb * 0.65, 2),
            'compute_cap': 'metal',
        }
    return {
        'backend': 'cpu',
        'device_str': 'cpu',
        'name': platform.processor() or 'CPU',
        'vram_gb': 4.0,
        'compute_cap': 'cpu',
    }


class GPUGuard:
    def __init__(self, hw: dict, policy: GuardPolicy):
        self.hw = hw
        self.policy = policy
        self.pid = os.getpid()
        self._last_poll = 0.0
        self.temp_c = 0.0
        self.power_w = 0.0
        self.gpu_util_pct = 0.0
        self.vram_used_gb = 0.0
        self.other_vram_mb = 0
        self.on_battery = False
        self.thermal_pause = False
        self.yield_pause = False
        self.pause_reason = ''

    def effective_vram_budget_gb(self) -> float:
        frac_cap = self.hw['vram_gb'] * self.policy.vram_fraction
        if self.policy.max_vram_gb > 0:
            return min(frac_cap, self.policy.max_vram_gb)
        return frac_cap

    def recommend_training_profile(self) -> tuple[int, str]:
        """
        Smart 3-tier VRAM optimizer:
          1) Prefer Checkpointing OFF if VRAM fits (maximizes compute utilization!)
          2) Selective Checkpointing (50% layers, only ~10% compute overhead)
          3) Full Checkpointing for 6-8 GB GPUs
        Returns (micro_batch_size, grad_ckpt_mode).
        """
        budget = self.effective_vram_budget_gb()
        backend = self.hw['backend']
        if backend == 'cpu':
            return 1, 'full'
        if backend == 'mps':
            if budget >= 24:
                return 4, 'none'
            if budget >= 14:
                return 2, 'selective'
            return 1, 'full'
        # CUDA
        if budget >= 21:
            return 8, 'none'
        if budget >= 14:
            return 4, 'none'
        if budget >= 10:
            return 2, 'none'        # 12 GB 4080 Laptop: bs=2 with NO checkpointing -> 95-100% compute!
        if budget >= 7.5:
            return 2, 'selective'
        return 1, 'full'

    def poll(self, force: bool = False):
        now = time.time()
        if not force and (now - self._last_poll) < 2.0:
            return
        self._last_poll = now
        self.on_battery = is_on_battery()

        if self.hw['backend'] == 'cuda':
            try:
                self.vram_used_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
            except Exception:
                pass
            try:
                out = subprocess.check_output(
                    ['nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu,power.draw,utilization.gpu', '--format=csv,noheader,nounits'],
                    text=True,
                    timeout=3,
                ).strip()
                t_s, p_s, u_s = [x.strip() for x in out.split(',')]
                self.temp_c = float(t_s)
                self.power_w = float(p_s)
                self.gpu_util_pct = float(u_s)
            except Exception:
                pass
            if self.policy.yield_to_other_apps:
                try:
                    pout = subprocess.check_output(
                        ['nvidia-smi', '-i', '0', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                        text=True,
                        timeout=3,
                    ).strip()
                    other_mb = 0
                    for line in pout.splitlines():
                        parts = [x.strip() for x in line.split(',')]
                        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) != self.pid:
                            try:
                                other_mb += int(float(parts[1]))
                            except Exception:
                                pass
                    self.other_vram_mb = other_mb
                except Exception:
                    self.other_vram_mb = 0

        elif self.hw['backend'] == 'mps':
            try:
                self.vram_used_gb = torch.mps.current_allocated_memory() / (1024 ** 3)
            except Exception:
                pass
            try:
                out = subprocess.check_output(
                    ['ioreg', '-r', '-d', '1', '-w', '0', '-c', 'IOAccelerator'],
                    text=True,
                    timeout=2,
                )
                m = re.search(r'"Device Utilization %"\s*=\s*(\d+)', out)
                if m:
                    self.gpu_util_pct = float(m.group(1))
                if self.vram_used_gb < 0.01:
                    mm = re.search(r'"In use system memory"\s*=\s*(\d+)', out)
                    if mm:
                        self.vram_used_gb = int(mm.group(1)) / (1024 ** 3)
            except Exception:
                pass

        # Evaluate pause conditions
        if self.policy.pause_on_battery and self.on_battery:
            self.pause_reason = '배터리 전원 감지 (충전기 연결 시 자동 재개)'
        elif self.temp_c >= self.policy.emergency_temp_c:
            self.thermal_pause = True
            self.pause_reason = f'GPU 과열 보호 ({self.temp_c:.0f}℃ ≥ {self.policy.emergency_temp_c:.0f}℃)'
        elif self.thermal_pause and self.temp_c > (self.policy.target_temp_c - 5.0):
            self.pause_reason = f'GPU 쿨다운 중 ({self.temp_c:.0f}℃ → {self.policy.target_temp_c - 5:.0f}℃)'
        elif self.policy.yield_to_other_apps and self.other_vram_mb >= self.policy.other_app_vram_mb:
            self.yield_pause = True
            self.pause_reason = f'다른 GPU 앱 감지 ({self.other_vram_mb} MB 사용 중 → 자동 양보)'
        else:
            self.thermal_pause = False
            self.yield_pause = False
            self.pause_reason = ''

    def should_pause(self) -> tuple[bool, str]:
        self.poll()
        return (bool(self.pause_reason), self.pause_reason)

    def compute_step_sleep(self, step_sec: float) -> float:
        """
        Smoothly pace steps according to:
          1) Preset duty_cycle (e.g. quiet=0.50 -> sleep = step_sec)
          2) Soft thermal cap (if temp approaches target_temp_c, add smooth breathing room)
        """
        duty = max(0.20, min(1.0, self.policy.duty_cycle))
        base_sleep = step_sec * (1.0 - duty) / duty if duty < 0.99 else 0.0

        thermal_sleep = 0.0
        if self.temp_c > 0 and self.temp_c >= (self.policy.target_temp_c - 1.0):
            over = self.temp_c - (self.policy.target_temp_c - 1.0)
            thermal_sleep = min(2.0, step_sec * 0.25 * (1.0 + over * 0.5))

        return max(base_sleep, thermal_sleep)

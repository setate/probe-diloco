# ProbeDiLoCo — Elastic Distributed LLM Training (macOS + Windows + Linux)

집에 있는 이기종 GPU(Linux NVIDIA 서버, Windows RTX 랩탑, macOS Apple Silicon)를 하나의 분산 학습 클러스터로 묶는 **Async DiLoCo 기반 분산 LLM 학습 시스템**입니다.

---

## 주요 특징

- **완전한 자유 합류 · 이탈 (Plug-and-Play)**:
  - 아무 기기나 켜면 최신 마스터 모델 + 안 겹치는 데이터 조각(5~20 MB)을 자동으로 받아 즉시 참여합니다.
  - 노트북을 끄거나 Wi-Fi가 끊겨도 코디네이터가 Lease 만료 후 조각을 자동 회수하므로 **클러스터 학습이 1초도 멈추지 않습니다.**
- **외부 도메인 / Cloudflare Tunnel 완벽 대응**:
  - 가중치 변화량(`Δ`)을 **INT8 블록 양자화(~50% 압축) + 32 MB 분할 업로드**로 전송해 Cloudflare 100 MB 업로드 제한을 안전하게 통과합니다.
  - 대시보드(`GET /`)는 공개 읽기 전용, 워커 참여 API는 Bearer 토큰 인증 + NaN/이상치 자동 차단(Health Gate).
- **기여자 중심 GPU 보호 앱 (macOS & Windows 네이티브 창)**:
  - **3단계 모드**: `조용 (Quiet · 50%)` / `균형 (Balanced · 80%)` / `최대 (Turbo · 100%)`
  - **부드러운 온도 상한 제어** + 과열(85℃) 자동 쿨다운
  - **자동 VRAM 최적화 + Auto-OOM 복구** (6 GB ~ 48 GB VRAM 자동 대응: Checkpointing OFF → Selective → Full)
  - **배터리 전환 시 자동 일시정지** & **게임/영상편집 앱 감지 시 GPU 자동 양보**
  - 종료 시 진행 중 일감 즉시 반납 & VRAM 100% 반환

---

## 빠른 시작 (기여자용 데스크톱 앱)

### 방법 1: 원클릭 1줄 설치 (권장 · OS 보안 경고 / 백신 오탐 0%)
최초 1회만 복붙하면 **자동으로 최신 버전을 설치하고 바탕화면에 더블클릭 바로가기를 생성**한 뒤 앱 창을 바로 열어줍니다. (다음부터는 바탕화면 아이콘만 더블클릭하면 매번 자동 업데이트 후 실행됩니다!)

- **Windows (CMD / PowerShell 어디서나 · NVIDIA GPU)**:
  ```cmd
  powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/setate/probe-diloco/main/install.ps1 | iex"
  ```
- **macOS (Apple Silicon) / Linux**:
  ```bash
  curl -LsSf https://raw.githubusercontent.com/setate/probe-diloco/main/install.sh | sh
  ```

### 방법 2: GitHub Releases 단독 실행파일
[Releases](../../releases)에서 `ProbeDiLoCo-macOS-arm64.zip` 또는 `ProbeDiLoCo.exe` 다운로드 *(코드 서명 미적용이라 OS 경고가 뜰 수 있으므로 방법 1을 권장합니다.)*

### 방법 2: 소스에서 바로 실행
- **macOS**: `launch_mac.command` 더블클릭
- **Windows**: `launch_windows.bat` 더블클릭
- **CLI 헤드리스 실행 (Linux/서버 등)**:
  ```bash
  python worker/engine.py \
    --server https://train.yourdomain.com \
    --token YOUR_TOKEN \
    --name my-rtx4080 \
    --mode balanced
  ```

---

## 코디네이터 서버 실행 (호스트용)

```bash
export DILOCO_TOKEN="your-secret-worker-token"
python coordinator/server.py \
  --host 0.0.0.0 \
  --port 8800 \
  --data-dir /mnt/strata-ssd/llm-200m/data \
  --work-dir /mnt/strata-ssd/probe-diloco \
  --backup-dir /home/probe/llm/probe-diloco/backup
```

- 실시간 클러스터 대시보드: `http://<host>:8800` (외부 도메인/Cloudflare Tunnel로 바로 연결 가능)
- 워커 참여 엔드포인트는 모두 `Authorization: Bearer $DILOCO_TOKEN` 인증 필요

---

## 디렉터리 구조

```
probe-diloco/
├── shared/
│   ├── model.py          # ProbeLLM (RMSNorm, QK-Norm, RoPE, GQA, SwiGLU, Selective Checkpointing)
│   └── protocol.py       # FP16 스냅샷 + INT8 블록 양자화 델타 + 32MB 청크 프로토콜
├── coordinator/
│   └── server.py         # Async DiLoCo 파라미터 서버 + 데이터 배급 + 실시간 웹 대시보드
├── worker/
│   ├── gpu_guard.py      # 기여자 GPU 보호 (온도/전력/VRAM/배터리/외부앱 양보)
│   └── engine.py         # CUDA / Apple MPS 크로스플랫폼 DiLoCo 워커 엔진
├── app/
│   ├── desktop_app.py    # macOS / Windows 네이티브 데스크톱 컨트롤 앱 (pywebview)
│   └── launcher.py       # 경량 독립 실행 부트스트래퍼 (PyInstaller 패키징용)
├── launch_mac.command    # macOS 원클릭 실행기
├── launch_windows.bat    # Windows 원클릭 실행기
└── .github/workflows/
    └── build-release.yml # macOS arm64 + Windows x64 자동 빌드 워크플로
```

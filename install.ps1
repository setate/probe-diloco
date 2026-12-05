# ProbeDiLoCo Windows One-Line Installer & Auto-Updating Launcher
# Usage: irm https://raw.githubusercontent.com/setate/probe-diloco/main/install.ps1 | iex

$ErrorActionPreference = "Stop"
$BaseDir = Join-Path $env:USERPROFILE ".probe-diloco"
$CodeDir = Join-Path $BaseDir "app_code"
$VenvDir = Join-Path $BaseDir "runtime"
$VerFile = Join-Path $CodeDir "VERSION"
$PyExe   = Join-Path $VenvDir "Scripts\python.exe"
$ApiUrl  = "https://api.github.com/repos/setate/probe-diloco/releases/latest"

New-Item -ItemType Directory -Force -Path $BaseDir | Out-Null

Write-Host "[ProbeDiLoCo] 최신 버전 확인 중..." -ForegroundColor Cyan
$rel = Invoke-RestMethod -Uri $ApiUrl -Headers @{ "User-Agent" = "ProbeDiLoCo-Installer" }
$tag = $rel.tag_name
$zipUrl = $rel.zipball_url
$localVer = if (Test-Path $VerFile) { (Get-Content $VerFile -Raw).Trim() } else { "" }

if ($localVer -ne $tag -or -not (Test-Path (Join-Path $CodeDir "app\desktop_app.py"))) {
    Write-Host "[ProbeDiLoCo] $tag 다운로드 중..." -ForegroundColor Cyan
    $tmpZip = Join-Path $BaseDir "release.zip"
    $tmpExt = Join-Path $BaseDir "extract_tmp"
    Invoke-WebRequest -Uri $zipUrl -OutFile $tmpZip -Headers @{ "User-Agent" = "ProbeDiLoCo-Installer" }
    if (Test-Path $tmpExt) { Remove-Item -Recurse -Force $tmpExt }
    Expand-Archive -Path $tmpZip -DestinationPath $tmpExt -Force
    $inner = Get-ChildItem -Path $tmpExt -Directory | Select-Object -First 1
    if (Test-Path $CodeDir) { Remove-Item -Recurse -Force $CodeDir }
    Move-Item -Path $inner.FullName -Destination $CodeDir
    Set-Content -Path $VerFile -Value $tag -Encoding UTF8
    Remove-Item -Force $tmpZip -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $tmpExt -ErrorAction SilentlyContinue
    Write-Host "[ProbeDiLoCo] $tag 설치 완료!" -ForegroundColor Green
}

# Ensure uv (official signed binary)
$uvBin = (Get-Command uv -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue)
if (-not $uvBin) {
    $cand = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $cand) { $uvBin = $cand }
}
if (-not $uvBin) {
    Write-Host "[ProbeDiLoCo] 공식 uv 런타임 매니저 설치 중..." -ForegroundColor Cyan
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $uvBin = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
}

$readyMarker = Join-Path $BaseDir "runtime_ready_v1"
if (-not (Test-Path $PyExe) -or -not (Test-Path $readyMarker)) {
    Write-Host "[ProbeDiLoCo] Python 3.12 + PyTorch CUDA 런타임 설치 중 (최초 1회, 약 1~2분)..." -ForegroundColor Cyan
    & $uvBin venv $VenvDir --python 3.12
    & $uvBin pip install --python $PyExe torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    & $uvBin pip install --python $PyExe fastapi uvicorn httpx numpy pywebview
    Set-Content -Path $readyMarker -Value "ok"
}

# Create double-clickable Desktop shortcut that auto-updates on every launch
$runnerBat = Join-Path $BaseDir "RunProbeDiLoCo.bat"
@"
@echo off
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/setate/probe-diloco/main/install.ps1 | iex"
"@ | Set-Content -Path $runnerBat -Encoding ASCII

try {
    $desktop = [Environment]::GetFolderPath("Desktop")
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut((Join-Path $desktop "ProbeDiLoCo.lnk"))
    $sc.TargetPath = $PyExe
    $sc.Arguments = "`"$(Join-Path $CodeDir 'app\launcher.py')`""
    $sc.WorkingDirectory = $CodeDir
    $sc.WindowStyle = 7
    $sc.Save()
    Write-Host "[ProbeDiLoCo] 바탕화면에 'ProbeDiLoCo' 바로가기 생성 완료!" -ForegroundColor Green
} catch {}

Write-Host "[ProbeDiLoCo] 앱을 실행합니다..." -ForegroundColor Green
$env:PYTHONPATH = $CodeDir
& $PyExe (Join-Path $CodeDir "app\desktop_app.py")

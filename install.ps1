$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$BaseDir = Join-Path $env:USERPROFILE ".probe-diloco"
$CodeDir = Join-Path $BaseDir "app_code"
$VenvDir = Join-Path $BaseDir "runtime"
$VerFile = Join-Path $CodeDir "VERSION"
$PyExe   = Join-Path $VenvDir "Scripts\python.exe"
$ApiUrl  = "https://api.github.com/repos/setate/probe-diloco/releases/latest"

New-Item -ItemType Directory -Force -Path $BaseDir | Out-Null

Write-Host "[ProbeDiLoCo] Checking latest release..." -ForegroundColor Cyan
$rel = Invoke-RestMethod -Uri $ApiUrl -Headers @{ "User-Agent" = "ProbeDiLoCo-Installer" }
$tag = $rel.tag_name
$zipUrl = $rel.zipball_url
$localVer = ""
if (Test-Path $VerFile) {
    $localVer = (Get-Content $VerFile -Raw).Trim()
}

if (($localVer -ne $tag) -or (-not (Test-Path (Join-Path $CodeDir "app\desktop_app.py")))) {
    Write-Host "[ProbeDiLoCo] Downloading $tag..." -ForegroundColor Cyan
    $tmpZip = Join-Path $BaseDir "release.zip"
    $tmpExt = Join-Path $BaseDir "extract_tmp"
    Invoke-WebRequest -Uri $zipUrl -OutFile $tmpZip -Headers @{ "User-Agent" = "ProbeDiLoCo-Installer" }
    if (Test-Path $tmpExt) { Remove-Item -Recurse -Force $tmpExt }
    Expand-Archive -Path $tmpZip -DestinationPath $tmpExt -Force
    $inner = Get-ChildItem -Path $tmpExt -Directory | Select-Object -First 1
    if (Test-Path $CodeDir) { Remove-Item -Recurse -Force $CodeDir }
    Move-Item -Path $inner.FullName -Destination $CodeDir
    Set-Content -Path $VerFile -Value $tag -Encoding ASCII
    Remove-Item -Force $tmpZip -ErrorAction SilentlyContinue
    Remove-Item -Recurse -Force $tmpExt -ErrorAction SilentlyContinue
    Write-Host "[ProbeDiLoCo] Installed $tag!" -ForegroundColor Green
}

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$uvBin = if ($uvCmd) { $uvCmd.Source } else { "" }
if (-not $uvBin) {
    $cand = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $cand) { $uvBin = $cand }
}
if (-not $uvBin) {
    Write-Host "[ProbeDiLoCo] Installing uv..." -ForegroundColor Cyan
    Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression
    $uvBin = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
}

$readyMarker = Join-Path $BaseDir "runtime_ready_v1"
if ((-not (Test-Path $PyExe)) -or (-not (Test-Path $readyMarker))) {
    Write-Host "[ProbeDiLoCo] Installing Python 3.12 + PyTorch CUDA runtime (first time only, ~1-2 min)..." -ForegroundColor Cyan
    & $uvBin venv $VenvDir --python 3.12
    & $uvBin pip install --python $PyExe torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    & $uvBin pip install --python $PyExe fastapi uvicorn httpx numpy pywebview
    Set-Content -Path $readyMarker -Value "ok" -Encoding ASCII
}

try {
    $desktop = [Environment]::GetFolderPath("Desktop")
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut((Join-Path $desktop "ProbeDiLoCo.lnk"))
    $sc.TargetPath = $PyExe
    $sc.Arguments = '"' + (Join-Path $CodeDir "app\launcher.py") + '"'
    $sc.WorkingDirectory = $CodeDir
    $sc.WindowStyle = 7
    $sc.Save()
    Write-Host "[ProbeDiLoCo] Desktop shortcut created: ProbeDiLoCo" -ForegroundColor Green
} catch {
    Write-Host "[ProbeDiLoCo] Shortcut creation skipped." -ForegroundColor Yellow
}

Write-Host "[ProbeDiLoCo] Launching app..." -ForegroundColor Green
$env:PYTHONPATH = $CodeDir
& $PyExe (Join-Path $CodeDir "app\desktop_app.py")

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$BaseDir = "C:\Users\Public\ProbeDiLoCo"
$CodeDir = Join-Path $BaseDir "app_code"
$PyDir   = Join-Path $BaseDir "py312"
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
    Invoke-WebRequest -UseBasicParsing -Uri $zipUrl -OutFile $tmpZip -Headers @{ "User-Agent" = "ProbeDiLoCo-Installer" }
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

function Find-SignedPython {
    $candidates = @(
        (Join-Path $PyDir "python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
        "C:\Program Files\Python312\python.exe",
        "C:\Program Files\Python311\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) {
            try {
                $ok = & $c -c "import sys; print(sys.version_info[:2] == (3,12) or sys.version_info[:2] == (3,11))" 2>$null
                if ($ok -eq "True") { return $c }
            } catch {}
        }
    }
    return ""
}

$SysPy = Find-SignedPython
if (-not $SysPy) {
    Write-Host "[ProbeDiLoCo] Downloading official PSF-signed Python 3.12.8..." -ForegroundColor Cyan
    $pyInst = Join-Path $BaseDir "python-3.12.8-amd64.exe"
    Invoke-WebRequest -UseBasicParsing -Uri "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe" -OutFile $pyInst
    Write-Host "[ProbeDiLoCo] Installing signed Python 3.12.8 into $PyDir (~30s)..." -ForegroundColor Cyan
    Start-Process -FilePath $pyInst -ArgumentList "/quiet", "InstallAllUsers=0", "PrependPath=0", "Include_test=0", "Include_doc=0", "TargetDir=$PyDir" -Wait
    Remove-Item -Force $pyInst -ErrorAction SilentlyContinue
    $SysPy = Find-SignedPython
}
if (-not $SysPy) {
    throw "Failed to install official Python 3.12.8"
}
Write-Host "[ProbeDiLoCo] Using official signed Python: $SysPy" -ForegroundColor Green

$readyMarker = Join-Path $BaseDir "runtime_ready_v3"
if ((-not (Test-Path $PyExe)) -or (-not (Test-Path $readyMarker))) {
    if (Test-Path $VenvDir) { Remove-Item -Recurse -Force $VenvDir }
    Write-Host "[ProbeDiLoCo] Creating venv in pure-ASCII path $VenvDir..." -ForegroundColor Cyan
    & $SysPy -m venv $VenvDir
    Write-Host "[ProbeDiLoCo] Installing PyTorch CUDA 12.4 + API packages (~1-2 min)..." -ForegroundColor Cyan
    & $PyExe -m pip install --no-cache-dir --upgrade pip
    & $PyExe -m pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    & $PyExe -m pip install --no-cache-dir fastapi uvicorn httpx numpy
    Set-Content -Path $readyMarker -Value "ok" -Encoding ASCII
}

try {
    $desktop = [Environment]::GetFolderPath("Desktop")
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut((Join-Path $desktop "ProbeDiLoCo.lnk"))
    $sc.TargetPath = $PyExe
    $sc.Arguments = '"' + (Join-Path $CodeDir "app\desktop_app.py") + '"'
    $sc.WorkingDirectory = $CodeDir
    $sc.WindowStyle = 7
    $sc.Save()
    Write-Host "[ProbeDiLoCo] Desktop shortcut created: ProbeDiLoCo" -ForegroundColor Green
} catch {}

Write-Host "[ProbeDiLoCo] Launching app window..." -ForegroundColor Green
$env:PYTHONPATH = $CodeDir
& $PyExe (Join-Path $CodeDir "app\desktop_app.py")

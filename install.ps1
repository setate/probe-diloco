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

function Find-SignedPython {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
        "C:\Program Files\Python312\python.exe",
        "C:\Program Files\Python311\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    foreach ($cmdName in @("python3.12", "python3.11", "python")) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd -and ($cmd.Source -notlike "*WindowsApps*")) {
            try {
                $ver = & $cmd.Source -c "import sys; print(sys.version_info[:2] >= (3,10) and sys.version_info[:2] <= (3,12))" 2>$null
                if ($ver -eq "True") { return $cmd.Source }
            } catch {}
        }
    }
    return ""
}

$SysPy = Find-SignedPython
if (-not $SysPy) {
    Write-Host "[ProbeDiLoCo] Installing official signed Python 3.12 via winget (Smart App Control safe)..." -ForegroundColor Cyan
    winget install -e --id Python.Python.3.12 --scope user --accept-source-agreements --accept-package-agreements
    $SysPy = Find-SignedPython
}
if (-not $SysPy) {
    throw "Could not find signed Python 3.10-3.12. Please install Python 3.12 from https://www.python.org/downloads/ and re-run."
}
Write-Host "[ProbeDiLoCo] Using signed Python: $SysPy" -ForegroundColor Green

$readyMarker = Join-Path $BaseDir "runtime_ready_v2"
if ((-not (Test-Path $PyExe)) -or (-not (Test-Path $readyMarker))) {
    if (Test-Path $VenvDir) { Remove-Item -Recurse -Force $VenvDir }
    Write-Host "[ProbeDiLoCo] Creating venv with signed Python..." -ForegroundColor Cyan
    & $SysPy -m venv $VenvDir
    Write-Host "[ProbeDiLoCo] Installing PyTorch CUDA + dependencies (first time only, ~1-2 min)..." -ForegroundColor Cyan
    & $PyExe -m pip install --upgrade pip
    & $PyExe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    & $PyExe -m pip install fastapi uvicorn httpx numpy pywebview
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
} catch {
    Write-Host "[ProbeDiLoCo] Shortcut creation skipped." -ForegroundColor Yellow
}

Write-Host "[ProbeDiLoCo] Launching app..." -ForegroundColor Green
$env:PYTHONPATH = $CodeDir
& $PyExe (Join-Path $CodeDir "app\desktop_app.py")

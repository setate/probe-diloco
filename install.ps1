$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$BaseDir = "C:\Users\Public\ProbeDiLoCo"
$CodeDir = Join-Path $BaseDir "app_code"
$PyDir   = Join-Path $BaseDir "python_embed"
$VerFile = Join-Path $CodeDir "VERSION"
$PyExe   = Join-Path $PyDir "python.exe"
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

$readyMarker = Join-Path $BaseDir "runtime_ready_v4"
if ((-not (Test-Path $PyExe)) -or (-not (Test-Path $readyMarker))) {
    if (Test-Path $PyDir) { Remove-Item -Recurse -Force $PyDir }
    New-Item -ItemType Directory -Force -Path $PyDir | Out-Null

    Write-Host "[ProbeDiLoCo] Downloading official PSF-signed Python 3.12.8 Embeddable ZIP (11 MB)..." -ForegroundColor Cyan
    $pyZip = Join-Path $BaseDir "python-3.12.8-embed-amd64.zip"
    Invoke-WebRequest -UseBasicParsing -Uri "https://www.python.org/ftp/python/3.12.8/python-3.12.8-embed-amd64.zip" -OutFile $pyZip
    Expand-Archive -Path $pyZip -DestinationPath $PyDir -Force
    Remove-Item -Force $pyZip -ErrorAction SilentlyContinue

    $pthFile = Join-Path $PyDir "python312._pth"
    $pthContent = "python312.zip`r`n.`r`nLib\site-packages`r`n..\app_code`r`nimport site`r`n"
    [System.IO.File]::WriteAllText($pthFile, $pthContent, [System.Text.Encoding]::ASCII)

    Write-Host "[ProbeDiLoCo] Installing pip..." -ForegroundColor Cyan
    $getPip = Join-Path $BaseDir "get-pip.py"
    Invoke-WebRequest -UseBasicParsing -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip
    & $PyExe $getPip --no-warn-script-location
    Remove-Item -Force $getPip -ErrorAction SilentlyContinue

    Write-Host "[ProbeDiLoCo] Installing PyTorch CUDA 12.4 + API packages (~1-2 min)..." -ForegroundColor Cyan
    & $PyExe -m pip install --no-cache-dir --no-warn-script-location torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    & $PyExe -m pip install --no-cache-dir --no-warn-script-location fastapi uvicorn httpx numpy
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

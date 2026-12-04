# VisionForge automatic installer — Windows.
#
# First run:  checks Node.js 18+ and Python 3.10+, installs them with winget
#             if missing, creates the engine venv, installs dependencies,
#             then starts VisionForge (engine on http://127.0.0.1:8000, UI on Vite).
# Later runs:  everything already installed is skipped — it just starts
#             VisionForge. Safe to run twice: nothing is ever deleted
#             (workspace/, engine/venv and node_modules are left untouched).
#
# Usage: double-click install-windows.bat (it runs this file).
# winget may show a Windows permission prompt (UAC) while installing
# Node.js or Python — that is normal, click Yes.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Say($msg)  { Write-Host ""; Write-Host "==> $msg" }
function Skip($msg) { Write-Host "    (already done, skipping) $msg" }

function Test-Command($name) {
  $null -ne (Get-Command $name -ErrorAction SilentlyContinue)
}

function Get-NodeMajor {
  if (-not (Test-Command node)) { return 0 }
  $v = (& node --version) 2>$null
  if ($v -match '^v(\d+)') { return [int]$Matches[1] }
  return 0
}

function Test-PythonOk {
  # Returns the working Python command ("python" or "py"), or $null.
  foreach ($cmd in @("python", "py")) {
    if (Test-Command $cmd) {
      $ok = & $cmd -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
      if ($LASTEXITCODE -eq 0) { return $cmd }
    }
  }
  return $null
}

function Refresh-Path {
  # winget installs into a new folder; pick it up without reopening the window.
  $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
              [System.Environment]::GetEnvironmentVariable("Path", "User")
}

function Get-FilesHash($paths) {
  $sha = [System.Security.Cryptography.SHA256]::Create()
  foreach ($p in $paths) {
    if (Test-Path $p) {
      $bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $p).Path)
      $sha.TransformBlock($bytes, 0, $bytes.Length, $null, 0) | Out-Null
    } else {
      $missing = [System.Text.Encoding]::UTF8.GetBytes("<missing>")
      $sha.TransformBlock($missing, 0, $missing.Length, $null, 0) | Out-Null
    }
  }
  $sha.TransformFinalBlock([byte[]]@(), 0, 0) | Out-Null
  return ([BitConverter]::ToString($sha.Hash).Replace("-", "").ToLower())
}

function Test-NeedsNpmInstall {
  if (-not (Test-Path node_modules)) { return $true }
  $current = Get-FilesHash @("package.json", "package-lock.json", "apps\desktop\package.json")
  $saved = ""
  if (Test-Path node_modules\.visionforge-npm.sha256) {
    $saved = (Get-Content node_modules\.visionforge-npm.sha256 -Raw).Trim()
  }
  return $current -ne $saved
}

function Test-NeedsPipInstall {
  if (-not (Test-Path engine\venv\.requirements.sha256)) { return $true }
  $current = Get-FilesHash @("engine\requirements.txt")
  $saved = (Get-Content engine\venv\.requirements.sha256 -Raw).Trim()
  return $current -ne $saved
}

# --- 1. Node.js and Python ---------------------------------------------------

Say "Checking Node.js and Python..."

if ((Get-NodeMajor) -ge 18 -and (Test-Command npm)) {
  Skip "Node.js $(& node --version) and npm are installed."
} else {
  Say "Node.js 18+ (or npm) is missing — installing it with winget."
  if (-not (Test-Command winget)) {
    Write-Host "ERROR: Node.js 18+ is missing and winget is not available on this Windows."
    Write-Host "Install Node.js from https://nodejs.org, close this window, and run the installer again."
    exit 1
  }
  winget install --id OpenJS.NodeJS.LTS --accept-source-agreements --accept-package-agreements
  Refresh-Path
}

$pythonCmd = Test-PythonOk
if ($null -ne $pythonCmd) {
  Skip "Python $(& $pythonCmd --version) is installed."
} else {
  Say "Python 3.10+ is missing — installing it with winget."
  if (-not (Test-Command winget)) {
    Write-Host "ERROR: Python 3.10+ is missing and winget is not available on this Windows."
    Write-Host "Install Python from https://www.python.org (check 'Add Python to PATH'), close this window, and run the installer again."
    exit 1
  }
  winget install --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
  Refresh-Path
  $pythonCmd = Test-PythonOk
}

# Final check: fail with a clear message instead of breaking later.
if ((Get-NodeMajor) -lt 18 -or -not (Test-Command npm)) {
  Write-Host "ERROR: Node.js 18+ and npm are still not available."
  Write-Host "If winget just installed Node.js, close this window and run install-windows.bat again."
  Write-Host "Otherwise install Node.js 18+ from https://nodejs.org and run the installer again."
  exit 1
}
if ($null -eq $pythonCmd) {
  Write-Host "ERROR: Python 3.10+ is still not available."
  Write-Host "If winget just installed Python, close this window and run install-windows.bat again."
  Write-Host "Otherwise install Python 3.10+ from https://www.python.org (check 'Add Python to PATH') and run the installer again."
  exit 1
}

# --- 2. JavaScript dependencies ----------------------------------------------

if (Test-NeedsNpmInstall) {
  Say "Installing the desktop dependencies (first time, or package files changed)..."
  & npm.cmd install
  if ($LASTEXITCODE -ne 0) { exit 1 }
  # The marker is only written if npm actually created node_modules;
  # if it did not, the next run will simply try the install again.
  if (Test-Path node_modules) {
    Get-FilesHash @("package.json", "package-lock.json", "apps\desktop\package.json") |
      Set-Content node_modules\.visionforge-npm.sha256 -NoNewline
  }
} else {
  Skip "Desktop dependencies are installed."
}

# --- 3. Python engine ----------------------------------------------------------

if (-not (Test-Path engine\venv)) {
  Say "Creating the engine environment (engine\venv)..."
  & $pythonCmd -m venv engine\venv
  if ($LASTEXITCODE -ne 0) { exit 1 }
  & engine\venv\Scripts\python.exe -m pip install --upgrade pip
  # NOTE: the root package.json starts the engine with "engine/venv/bin/python"
  # (a Unix path). A Windows venv only has Scripts\python.exe, so place a copy
  # at engine\venv\bin\python.exe so "npm run dev" works on Windows too.
  # It still uses this venv (pyvenv.cfg is found by walking up from bin\).
  New-Item -ItemType Directory -Force -Path engine\venv\bin | Out-Null
  Copy-Item engine\venv\Scripts\python.exe engine\venv\bin\python.exe -Force
}

if (Test-NeedsPipInstall) {
  Say "Installing the engine dependencies..."
  & engine\venv\Scripts\python.exe -m pip install -r engine\requirements.txt
  if ($LASTEXITCODE -ne 0) { exit 1 }
  Get-FilesHash @("engine\requirements.txt") |
    Set-Content engine\venv\.requirements.sha256 -NoNewline
} else {
  Skip "Engine dependencies are installed."
}

# --- 4. Already running? -------------------------------------------------------

if (Test-Command curl.exe) {
  & curl.exe -fsS --max-time 2 http://127.0.0.1:8000/health > $null 2>&1
  if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "VisionForge is already running."
    Write-Host "  Engine: http://127.0.0.1:8000"
    Write-Host "  App:    http://localhost:5173"
    exit 0
  }
}

# --- 5. Start VisionForge --------------------------------------------------------

Say "Starting VisionForge..."
Write-Host "Engine: http://127.0.0.1:8000"
Write-Host "App:    http://localhost:5173"
Write-Host "Keep this window open while you use VisionForge. Press Ctrl+C to stop it."
Write-Host ""
& npm.cmd run dev
exit $LASTEXITCODE

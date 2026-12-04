# VisionForge automatic installer — Windows.
#
# First run:  checks Node.js 18+ and Python 3.10+, installs them with winget
#             if missing, creates the engine venv, installs dependencies,
#             then starts VisionForge (engine on http://127.0.0.1:8000, UI on Vite).
# Later runs:  it first checks GitHub for a newer version and updates the
#             program files if yours is outdated (your projects in
#             workspace/ are kept), then skips everything already installed
#             and just starts VisionForge. Safe to run twice: nothing is
#             ever deleted (workspace/, engine/venv and node_modules are
#             moved aside during an update and moved back afterwards).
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

# --- 0. Check for updates ----------------------------------------------------
# VisionForge has no version tags or releases; the "latest version" is the
# HEAD commit of main on GitHub. If this copy is behind, the program files
# are replaced by the latest code. User data is never deleted: workspace/
# (projects, database, downloaded models) is moved aside first and moved
# back afterwards. engine/venv and node_modules are moved aside too, so
# they are not reinstalled from scratch; the hash markers below still
# decide whether npm/pip need to run again after an update.
# (PowerShell reads the whole script into memory before running it, so
# replacing this very file during an update is safe.)
$RepoSlug = "eduardodutragoncalves/visionforge"
$RepoUrl = "https://github.com/$RepoSlug.git"
$ApiUrl = "https://api.github.com/repos/$RepoSlug/commits/main"
$ZipUrl = "https://github.com/$RepoSlug/archive/refs/heads/main.zip"
$CommitMarker = ".visionforge-commit"

function Get-RemoteHead {
  # Returns the HEAD commit of main on GitHub, or $null when unreachable.
  if (Test-Command git) {
    $out = & git ls-remote $RepoUrl HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $out) {
      $sha = ($out -split "\s+")[0]
      if ($sha -match '^[0-9a-f]{40}$') { return $sha }
    }
  }
  try {
    $r = Invoke-RestMethod -Uri $ApiUrl -TimeoutSec 10 -ErrorAction Stop
    if ($r.sha -match '^[0-9a-f]{40}$') { return $r.sha }
  } catch { }
  return $null
}

function Test-EngineRunning {
  # Returns $true when the engine answers on its health endpoint.
  if (-not (Test-Command curl.exe)) { return $false }
  & curl.exe -fsS --max-time 2 http://127.0.0.1:8000/health > $null 2>&1
  return $LASTEXITCODE -eq 0
}

function Update-IfNeeded {
  Say "Checking for updates..."

  if (Test-EngineRunning) {
    Write-Host "    (VisionForge is already running — update skipped. Stop it and run the installer again to update.)"
    return
  }

  $remote = Get-RemoteHead
  if ($null -eq $remote) {
    Write-Host "    (could not reach GitHub — continuing with the installed version)"
    return
  }
  $remoteShort = $remote.Substring(0, 8)

  if (Test-Path .git) {
    # --- installed from a git clone -------------------------------------
    if (-not (Test-Command git)) {
      Write-Host "    (git is not installed — skipping the update)"
      return
    }
    $local = & git rev-parse HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $local -eq $remote) {
      Skip "VisionForge is up to date (commit $remoteShort)."
      Set-Content $CommitMarker -Value $remote -NoNewline
      return
    }
    # Only update copies cloned from the official repo (never a fork).
    $originUrl = & git config --get remote.origin.url 2>$null
    if ($originUrl -notmatch 'visionforge') {
      Write-Host "    (this copy was not cloned from the official VisionForge repo — skipping the update)"
      return
    }
    $localShort = "unknown"
    if ($local) { $localShort = $local.Substring(0, [Math]::Min(8, $local.Length)) }
    Say "Updating VisionForge: $localShort -> $remoteShort."
    Write-Host "    (your projects in workspace/ are kept; only the program files are replaced)"
    & git fetch origin main 2>$null
    if ($LASTEXITCODE -ne 0) {
      Write-Host "    (could not download the update — continuing with the installed version)"
      return
    }
    & git merge-base --is-ancestor HEAD origin/main 2>$null
    if ($LASTEXITCODE -ne 0) {
      Write-Host "    (the installed version has changes that are not on GitHub — skipping the update to avoid losing them)"
      return
    }
    & git reset --hard origin/main 2>$null
    if ($LASTEXITCODE -ne 0) {
      Write-Host "ERROR: the update failed. Your installed version was not changed."
      Write-Host "Try running the installer again, or download the latest version from https://github.com/$RepoSlug."
      exit 1
    }
    Set-Content $CommitMarker -Value $remote -NoNewline
    Say "VisionForge updated to $remoteShort."
    return
  }

  # --- installed from a ZIP download (no .git) ----------------------------
  # Fresh install: nothing installed yet — nothing to update; just record
  # the current commit so the next run can compare.
  if (-not (Test-Path $CommitMarker) -and -not (Test-Path workspace) -and -not (Test-Path node_modules) -and -not (Test-Path engine\venv)) {
    Set-Content $CommitMarker -Value $remote -NoNewline
    Skip "First install — no previous version to update."
    return
  }

  $local = ""
  if (Test-Path $CommitMarker) { $local = (Get-Content $CommitMarker -Raw).Trim() }
  if ($local -eq $remote) {
    Skip "VisionForge is up to date (commit $remoteShort)."
    return
  }
  $localShort = "unknown"
  if ($local) { $localShort = $local.Substring(0, [Math]::Min(8, $local.Length)) }
  Say "Updating VisionForge: $localShort -> $remoteShort."
  Write-Host "    (your projects in workspace/ are kept; only the program files are replaced)"

  $tmpDir = Join-Path $env:TEMP ("visionforge-update-" + [Guid]::NewGuid().ToString("N"))
  New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
  $zipPath = Join-Path $tmpDir "visionforge.zip"
  try {
    Invoke-WebRequest -Uri $ZipUrl -OutFile $zipPath -ErrorAction Stop
  } catch {
    Write-Host "    (could not download the update — continuing with the installed version)"
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    return
  }
  try {
    Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force -ErrorAction Stop
  } catch {
    Write-Host "ERROR: could not extract the update."
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    exit 1
  }
  $newRoot = Join-Path $tmpDir "visionforge-main"
  if (-not (Test-Path $newRoot)) {
    Write-Host "ERROR: the downloaded file did not contain the expected VisionForge folder."
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    exit 1
  }

  # Move user data and heavy folders aside, then replace the program files.
  $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
  $backupDir = Join-Path (Split-Path -Parent (Get-Location).Path) ("visionforge-backup-" + $stamp)
  try {
    New-Item -ItemType Directory -Force -Path $backupDir -ErrorAction Stop | Out-Null
    foreach ($item in @("workspace", "node_modules")) {
      if (Test-Path $item) { Move-Item $item (Join-Path $backupDir $item) -Force -ErrorAction Stop }
    }
    if (Test-Path engine\venv) {
      New-Item -ItemType Directory -Force -Path (Join-Path $backupDir "engine") -ErrorAction Stop | Out-Null
      Move-Item engine\venv (Join-Path $backupDir "engine\venv") -Force -ErrorAction Stop
    }
    # Delete everything else in the project folder.
    Get-ChildItem -Force | Remove-Item -Recurse -Force -ErrorAction Stop
    # Copy the new version in.
    Get-ChildItem -Force $newRoot | Copy-Item -Destination . -Recurse -Force -ErrorAction Stop
  } catch {
    Write-Host "ERROR: the update could not replace the program files: $($_.Exception.Message)"
    Write-Host "Your projects are safe in: $backupDir"
    Write-Host "Download the latest version from https://github.com/$RepoSlug, then move the workspace folder back."
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    exit 1
  }

  # Move the user data back. If this fails, stop and keep the backup visible.
  $restoreFailed = $false
  foreach ($item in @("workspace", "node_modules")) {
    $src = Join-Path $backupDir $item
    if (Test-Path $src) {
      try { Move-Item $src . -Force -ErrorAction Stop } catch { $restoreFailed = $true }
    }
  }
  if (Test-Path (Join-Path $backupDir "engine\venv")) {
    try { Move-Item (Join-Path $backupDir "engine\venv") engine\ -Force -ErrorAction Stop } catch { $restoreFailed = $true }
  }
  if ($restoreFailed) {
    Write-Host "ERROR: the update was downloaded, but your data could not be moved back."
    Write-Host "Your projects are safe in: $backupDir"
    Write-Host "Move the folders back by hand, then run the installer again."
    Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    exit 1
  }
  Remove-Item (Join-Path $backupDir "engine") -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item $backupDir -Force -ErrorAction SilentlyContinue
  Set-Content $CommitMarker -Value $remote -NoNewline
  Remove-Item $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
  Say "VisionForge updated to $remoteShort."
}

Update-IfNeeded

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

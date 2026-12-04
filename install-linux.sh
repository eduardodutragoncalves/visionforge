#!/usr/bin/env bash
# VisionForge automatic installer — Linux (Ubuntu/Debian, Fedora, Arch).
#
# First run:  checks Node.js 18+ and Python 3.10+, installs them if missing,
#             creates the engine venv, installs dependencies, then starts
#             VisionForge (engine on http://127.0.0.1:8000, UI on Vite).
# Later runs:  everything already installed is skipped — it just starts
#             VisionForge. Safe to run twice: nothing is ever deleted
#             (workspace/, engine/venv and node_modules are left untouched).
#
# Usage: ./install-linux.sh
set -euo pipefail

cd "$(dirname "$0")"

say()  { printf '\n==> %s\n' "$*"; }
skip() { printf '    (already done, skipping) %s\n' "$*"; }

# --- helpers ---------------------------------------------------------------

node_major() {
  # Prints the Node.js major version, or 0 if node is missing.
  if ! command -v node >/dev/null 2>&1; then echo 0; return; fi
  node -v 2>/dev/null | sed -E 's/^v([0-9]+).*/\1/' || echo 0
}

python_version_ok() {
  # True (exit 0) when python3 exists and is >= 3.10.
  command -v python3 >/dev/null 2>&1 || return 1
  python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null
}

hash_files() {
  # SHA-256 over the contents of the given files (missing file = placeholder).
  python3 - "$@" <<'PYEOF'
import hashlib, sys
h = hashlib.sha256()
for path in sys.argv[1:]:
    try:
        with open(path, "rb") as f:
            h.update(f.read())
    except FileNotFoundError:
        h.update(b"<missing>")
print(h.hexdigest())
PYEOF
}

needs_npm_install() {
  # True when node_modules is missing or package files changed since install.
  if [ ! -d node_modules ]; then return 0; fi
  local current saved
  current="$(hash_files package.json package-lock.json apps/desktop/package.json)"
  saved="$(cat node_modules/.visionforge-npm.sha256 2>/dev/null || true)"
  [ "$current" != "$saved" ]
}

needs_pip_install() {
  # True when the venv is new or requirements.txt changed since install.
  if [ ! -f engine/venv/.requirements.sha256 ]; then return 0; fi
  local current saved
  current="$(hash_files engine/requirements.txt)"
  saved="$(cat engine/venv/.requirements.sha256)"
  [ "$current" != "$saved" ]
}

# --- 1. Node.js and Python --------------------------------------------------

say "Checking Node.js and Python..."

if [ "$(node_major)" -ge 18 ] && command -v npm >/dev/null 2>&1; then
  skip "Node.js $(node -v) and npm are installed."
else
  say "Node.js 18+ (or npm) is missing — installing it now."
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y nodejs npm curl
    # Ubuntu/Debian ship an old Node.js in some releases; upgrade if needed.
    if [ "$(node_major)" -lt 18 ]; then
      say "The Node.js from apt is too old — installing Node.js 20 from NodeSource."
      curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
      sudo apt-get install -y nodejs
    fi
  elif command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y nodejs npm
  elif command -v pacman >/dev/null 2>&1; then
    sudo pacman -Sy --noconfirm nodejs npm
  else
    echo "ERROR: I don't know how to install Node.js on this system (no apt, dnf or pacman)."
    echo "Please install Node.js 18+ from https://nodejs.org and run this installer again."
    exit 1
  fi
fi

if python_version_ok; then
  skip "Python $(python3 --version 2>&1) is installed."
else
  say "Python 3.10+ is missing — installing it now."
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y python3 python3-venv python3-pip
  elif command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y python3 python3-pip
  elif command -v pacman >/dev/null 2>&1; then
    sudo pacman -Sy --noconfirm python python-pip
  else
    echo "ERROR: I don't know how to install Python on this system (no apt, dnf or pacman)."
    echo "Please install Python 3.10+ and run this installer again."
    exit 1
  fi
fi

# Final check: fail with a clear message instead of breaking later.
if [ "$(node_major)" -lt 18 ] || ! command -v npm >/dev/null 2>&1; then
  echo "ERROR: Node.js 18+ and npm are still not available."
  echo "Install Node.js 18+ from https://nodejs.org, close this terminal, and run the installer again."
  exit 1
fi
if ! python_version_ok; then
  echo "ERROR: Python 3.10+ is still not available."
  echo "Install Python 3.10+ for your system, close this terminal, and run the installer again."
  exit 1
fi

# --- 2. JavaScript dependencies ---------------------------------------------

if needs_npm_install; then
  say "Installing the desktop dependencies (first time, or package files changed)..."
  npm install
  # The marker is only written if npm actually created node_modules;
  # if it did not, the next run will simply try the install again.
  if [ -d node_modules ]; then
    hash_files package.json package-lock.json apps/desktop/package.json > node_modules/.visionforge-npm.sha256
  fi
else
  skip "Desktop dependencies are installed."
fi

# --- 3. Python engine ---------------------------------------------------------

if [ ! -d engine/venv ]; then
  say "Creating the engine environment (engine/venv)..."
  python3 -m venv engine/venv
  engine/venv/bin/python -m pip install --upgrade pip
fi

if needs_pip_install; then
  say "Installing the engine dependencies..."
  engine/venv/bin/python -m pip install -r engine/requirements.txt
  hash_files engine/requirements.txt > engine/venv/.requirements.sha256
else
  skip "Engine dependencies are installed."
fi

# --- 4. Already running? ------------------------------------------------------

if command -v curl >/dev/null 2>&1 && curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo
  echo "VisionForge is already running."
  echo "  Engine: http://127.0.0.1:8000"
  echo "  App:    http://localhost:5173"
  exit 0
fi

# --- 5. Start VisionForge -------------------------------------------------------

say "Starting VisionForge..."
echo "Engine: http://127.0.0.1:8000"
echo "App:    http://localhost:5173"
echo "Keep this terminal open while you use VisionForge. Press Ctrl+C to stop it."
echo
exec npm run dev

#!/usr/bin/env bash
# VisionForge automatic installer — Linux (Ubuntu/Debian, Fedora, Arch).
#
# First run:  checks Node.js 18+ and Python 3.10+, installs them if missing,
#             creates the engine venv, installs dependencies, then starts
#             VisionForge (engine on http://127.0.0.1:8000, UI on Vite).
# Later runs:  it first checks GitHub for a newer version and updates the
#             program files if yours is outdated (your projects in
#             workspace/ are kept), then skips everything already installed
#             and just starts VisionForge. Safe to run twice: nothing is
#             ever deleted (workspace/, engine/venv and node_modules are
#             moved aside during an update and moved back afterwards).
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

# --- 0. Check for updates -----------------------------------------------------
# VisionForge has no version tags or releases; the "latest version" is the
# HEAD commit of main on GitHub. If this copy is behind, the program files
# are replaced by the latest code. User data is never deleted: workspace/
# (projects, database, downloaded models) is moved aside first and moved
# back afterwards. engine/venv and node_modules are moved aside too, so
# they are not reinstalled from scratch; the hash markers below still
# decide whether npm/pip need to run again after an update.
REPO_SLUG="eduardodutragoncalves/visionforge"
REPO_URL="https://github.com/${REPO_SLUG}.git"
API_URL="https://api.github.com/repos/${REPO_SLUG}/commits/main"
ZIP_URL="https://github.com/${REPO_SLUG}/archive/refs/heads/main.zip"
COMMIT_MARKER=".visionforge-commit"

get_remote_head() {
  # Prints the HEAD commit of main on GitHub, or nothing when unreachable.
  local head
  if command -v git >/dev/null 2>&1; then
    head="$(git ls-remote "$REPO_URL" HEAD 2>/dev/null | awk '{print $1}')"
    if [ -n "$head" ]; then printf '%s' "$head"; return 0; fi
  fi
  if command -v curl >/dev/null 2>&1; then
    head="$(curl -fsSL --max-time 10 "$API_URL" 2>/dev/null | grep -m1 '"sha"' | sed -E 's/.*"sha": *"([0-9a-f]+)".*/\1/')"
    if [ -n "$head" ]; then printf '%s' "$head"; return 0; fi
  fi
  return 1
}

engine_running() {
  # True when the engine answers on its health endpoint.
  command -v curl >/dev/null 2>&1 && curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1
}

update_if_needed() {
  local remote local_head local_short backup_dir tmp_dir restore_failed
  say "Checking for updates..."

  if engine_running; then
    echo "    (VisionForge is already running — update skipped. Stop it and run the installer again to update.)"
    return 0
  fi

  remote="$(get_remote_head)" || remote=""
  if [ -z "$remote" ]; then
    echo "    (could not reach GitHub — continuing with the installed version)"
    return 0
  fi

  if [ -d .git ]; then
    # --- installed from a git clone -------------------------------------
    local_head="$(git rev-parse HEAD 2>/dev/null || true)"
    if [ "$local_head" = "$remote" ]; then
      skip "VisionForge is up to date (commit ${remote:0:8})."
      printf '%s' "$remote" > "$COMMIT_MARKER"
      return 0
    fi
    # Only update copies cloned from the official repo (never a fork).
    case "$(git config --get remote.origin.url 2>/dev/null || true)" in
      *visionforge*) ;;
      *)
        echo "    (this copy was not cloned from the official VisionForge repo — skipping the update)"
        return 0 ;;
    esac
    local_short="${local_head:0:8}"
    [ -z "$local_short" ] && local_short="unknown"
    say "Updating VisionForge: $local_short -> ${remote:0:8}."
    echo "    (your projects in workspace/ are kept; only the program files are replaced)"
    if ! git fetch origin main 2>/dev/null; then
      echo "    (could not download the update — continuing with the installed version)"
      return 0
    fi
    if ! git merge-base --is-ancestor HEAD origin/main 2>/dev/null; then
      echo "    (the installed version has changes that are not on GitHub — skipping the update to avoid losing them)"
      return 0
    fi
    if ! git reset --hard origin/main 2>/dev/null; then
      echo "ERROR: the update failed. Your installed version was not changed."
      echo "Try running the installer again, or download the latest version from https://github.com/${REPO_SLUG}."
      exit 1
    fi
    printf '%s' "$remote" > "$COMMIT_MARKER"
    say "VisionForge updated to ${remote:0:8}."
    return 0
  fi

  # --- installed from a ZIP download (no .git) ----------------------------
  # Fresh install: nothing installed yet — nothing to update; just record
  # the current commit so the next run can compare.
  if [ ! -f "$COMMIT_MARKER" ] && [ ! -d workspace ] && [ ! -d node_modules ] && [ ! -d engine/venv ]; then
    printf '%s' "$remote" > "$COMMIT_MARKER"
    skip "First install — no previous version to update."
    return 0
  fi

  local_head="$(cat "$COMMIT_MARKER" 2>/dev/null || true)"
  if [ "$local_head" = "$remote" ]; then
    skip "VisionForge is up to date (commit ${remote:0:8})."
    return 0
  fi
  local_short="${local_head:0:8}"
  [ -z "$local_short" ] && local_short="unknown"
  say "Updating VisionForge: $local_short -> ${remote:0:8}."
  echo "    (your projects in workspace/ are kept; only the program files are replaced)"

  tmp_dir="$(mktemp -d)"
  if ! curl -fsSL --max-time 120 -o "$tmp_dir/visionforge.zip" "$ZIP_URL" 2>/dev/null; then
    echo "    (could not download the update — continuing with the installed version)"
    rm -rf "$tmp_dir"
    return 0
  fi
  if command -v unzip >/dev/null 2>&1; then
    (cd "$tmp_dir" && unzip -q visionforge.zip) || {
      echo "ERROR: could not extract the update."
      rm -rf "$tmp_dir"; exit 1
    }
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
      "$tmp_dir/visionforge.zip" "$tmp_dir" || {
      echo "ERROR: could not extract the update."
      rm -rf "$tmp_dir"; exit 1
    }
  else
    echo "ERROR: cannot extract the update (neither unzip nor Python is available)."
    rm -rf "$tmp_dir"
    exit 1
  fi
  if [ ! -d "$tmp_dir/visionforge-main" ]; then
    echo "ERROR: the downloaded file did not contain the expected VisionForge folder."
    rm -rf "$tmp_dir"
    exit 1
  fi

  # Move user data and heavy folders aside, then replace the program files.
  # (Removing the running script itself is safe: bash keeps reading the
  # already-open file, and the replacement is a new file.)
  backup_dir="$(pwd)/../visionforge-backup-$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$backup_dir" || {
    echo "ERROR: could not create the backup folder next to the project."
    rm -rf "$tmp_dir"; exit 1
  }
  for item in workspace node_modules; do
    if [ -e "$item" ]; then mv "$item" "$backup_dir/" || {
      echo "ERROR: could not move $item aside for the update."
      echo "Anything already moved aside is in: $backup_dir"
      rm -rf "$tmp_dir"; exit 1
    }; fi
  done
  if [ -d engine/venv ]; then
    mkdir -p "$backup_dir/engine" || {
      echo "ERROR: could not create the backup folder next to the project."
      echo "Anything already moved aside is in: $backup_dir"
      rm -rf "$tmp_dir"; exit 1
    }
    mv engine/venv "$backup_dir/engine/" || {
      echo "ERROR: could not move the engine environment aside for the update."
      echo "Anything already moved aside is in: $backup_dir"
      rm -rf "$tmp_dir"; exit 1
    }
  fi
  if ! { find . -mindepth 1 -maxdepth 1 -exec rm -rf {} + && cp -a "$tmp_dir/visionforge-main/." .; }; then
    echo "ERROR: the update could not replace the program files."
    echo "Your projects are safe in: $backup_dir"
    echo "Download the latest version from https://github.com/${REPO_SLUG}, then move the workspace folder back."
    rm -rf "$tmp_dir"
    exit 1
  fi

  # Move the user data back. If this fails, stop and keep the backup visible.
  restore_failed=0
  for item in workspace node_modules; do
    if [ -e "$backup_dir/$item" ]; then mv "$backup_dir/$item" ./ || restore_failed=1; fi
  done
  if [ -e "$backup_dir/engine/venv" ]; then
    mv "$backup_dir/engine/venv" engine/ || restore_failed=1
  fi
  if [ "$restore_failed" -ne 0 ]; then
    echo "ERROR: the update was downloaded, but your data could not be moved back."
    echo "Your projects are safe in: $backup_dir"
    echo "Move the folders back by hand, then run the installer again."
    rm -rf "$tmp_dir"
    exit 1
  fi
  rmdir "$backup_dir/engine" 2>/dev/null || true
  rmdir "$backup_dir" 2>/dev/null || true
  printf '%s' "$remote" > "$COMMIT_MARKER"
  rm -rf "$tmp_dir"
  say "VisionForge updated to ${remote:0:8}."
}

update_if_needed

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

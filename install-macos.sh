#!/usr/bin/env bash
# VisionForge installer for macOS; project dependencies are managed locally.
set -euo pipefail

root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
installer="$root/scripts/install_visionforge.py"
if [[ ! -f "$installer" ]]; then
  printf '%s\n' "VisionForge installer files are incomplete. Download or clone the complete project." >&2
  exit 1
fi

python_works() {
  command -v "$1" >/dev/null 2>&1 &&
    "$1" -I -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' </dev/null >/dev/null 2>&1
}

if [[ -n "${VISIONFORGE_PYTHON:-}" ]]; then
  if ! python_works "$VISIONFORGE_PYTHON"; then
    printf '%s\n' 'VISIONFORGE_PYTHON must point to a working Python 3.10 or newer.' >&2
    exit 1
  fi
  exec "$VISIONFORGE_PYTHON" -I "$installer" "$@"
fi

for candidate in python3 python3.12 python3.11 python3.10 python3.13 python3.14 python; do
  # The system shim can trigger an Xcode Command Line Tools installation prompt.
  if [[ "$(command -v "$candidate" 2>/dev/null || true)" == /usr/bin/python3 ]] &&
    ! /usr/bin/xcode-select -p >/dev/null 2>&1; then
    continue
  fi
  if python_works "$candidate"; then
    exec "$candidate" -I "$installer" "$@"
  fi
done

cat >&2 <<'HELP'
Python 3.10 or newer is required. Install it from https://www.python.org/downloads/macos/
or use an existing Homebrew Python. Open a new terminal and retry.
You can set VISIONFORGE_PYTHON to the path of an existing compatible interpreter.
HELP
exit 1

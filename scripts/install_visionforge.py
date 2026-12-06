"""Shared VisionForge installer. Does not elevate or update the checkout."""
import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".visionforge"
VENV = ROOT / "engine" / "venv"
NODE_VERSION = "24.11.0"
# Published by https://nodejs.org/dist/v24.11.0/SHASUMS256.txt.
NODE_ARCHIVES = {
    "linux-x64.tar.xz": "46da9a098973ab7ba4fca76945581ecb2eaf468de347173897044382f10e0a0a",
    "linux-arm64.tar.xz": "33a6673b2c7bffeae9deec7f9f8b31aad9119b08f13d49b2ca3ee3bebfe8260f",
    "darwin-x64.tar.xz": "20e7138957b665ecfad519b656ad2a4e1d1b46c41c67f9a68842089a960c58be",
    "darwin-arm64.tar.xz": "30bbe12b71f5b89ba44e15dc0cfaf3c733538d46ee375691534b7bbe622225cc",
    "win-x64.zip": "1054540bce22b54ec7e50ebc078ec5d090700a77657607a58f6a64df21f49fdd",
    "win-arm64.zip": "12d3b1aa9696b7411e115a4fa2aef57f95560b5ee16bb62cd69843e535ec72be",
}


def node_asset(system, machine):
    os_name = {"Linux": "linux", "Darwin": "darwin", "Windows": "win"}.get(system)
    arch = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine.lower())
    suffix = f"{os_name}-{arch}." + ("zip" if os_name == "win" else "tar.xz")
    if suffix not in NODE_ARCHIVES:
        raise RuntimeError(f"Unsupported OS/CPU: {system} {machine}. Use a supported 64-bit Python and OS.")
    tag = f"node-v{NODE_VERSION}-{os_name}-{arch}"
    return tag, f"node-v{NODE_VERSION}-{suffix}", NODE_ARCHIVES[suffix]


def digest(path):
    with path.open("rb") as file:
        value = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            value.update(block)
        return value.hexdigest()


def safe_member(name, parent, tag):
    parts = PurePosixPath(name).parts
    if (not parts or parts[0] != tag or any(p in (".", "..") or "\\" in p or ":" in p for p in parts)):
        raise RuntimeError("Unexpected path in Node.js archive.")
    return parent.joinpath(*parts)


def unpack(archive, parent, tag):
    # Only regular files/directories. Rebuild Unix npm shims below rather
    # than letting an archive create links (including links outside staging).
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as source:
            for info in source.infolist():
                dest = safe_member(info.filename, parent, tag)
                if info.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif (info.external_attr >> 16) & 0o170000 != 0o120000:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(info) as src, dest.open("xb") as out:
                        shutil.copyfileobj(src, out)
    else:
        with tarfile.open(archive, "r:xz") as source:
            for info in source:
                dest = safe_member(info.name, parent, tag)
                if info.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif info.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with source.extractfile(info) as src, dest.open("xb") as out:
                        shutil.copyfileobj(src, out)
                    dest.chmod(info.mode & 0o777)


def node_paths(home, windows):
    if windows:
        return home / "node.exe", home / "node_modules/npm/bin/npm-cli.js"
    return home / "bin/node", home / "lib/node_modules/npm/bin/npm-cli.js"


def ensure_node(tag, filename, checksum, windows):
    home = STATE / tag
    node, npm = node_paths(home, windows)
    if node.is_file() and npm.is_file():
        return node, npm
    if home.exists():
        raise RuntimeError(f"Incomplete Node.js directory: {home}. Rename it and retry; your projects are elsewhere.")
    print(f"Downloading isolated Node.js {NODE_VERSION} from nodejs.org...", flush=True)
    with tempfile.TemporaryDirectory(prefix="node-", dir=STATE) as temp:
        staging = Path(temp)
        archive = staging / filename
        with urllib.request.urlopen(f"https://nodejs.org/dist/v{NODE_VERSION}/{filename}", timeout=45) as source:
            with archive.open("xb") as out:
                shutil.copyfileobj(source, out)
        if digest(archive) != checksum:
            raise RuntimeError("Node.js SHA-256 mismatch. Nothing was installed.")
        unpack(archive, staging, tag)
        new = staging / tag
        if not windows:
            for name, script in (("npm", "npm-cli.js"), ("npx", "npx-cli.js")):
                shim = new / "bin" / name
                if not shim.exists():
                    shim.write_text('#!/bin/sh\nbin=$(dirname -- "$0")\nexec "$bin/node" "$bin/../lib/node_modules/npm/bin/' + script + '" "$@"\n')
                    shim.chmod(0o755)
        if not all(path.is_file() for path in node_paths(new, windows)):
            raise RuntimeError("Node.js archive is missing node or npm.")
        try:
            new.rename(home)
        except OSError:
            if not (node.is_file() and npm.is_file()):
                raise
    return node, npm


def run(*args, env=None, capture=False):
    return subprocess.run([str(a) for a in args], cwd=ROOT, env=env, check=True, text=True,
                          encoding="utf-8" if capture else None, capture_output=capture).stdout


def fingerprint(inputs, extra):
    return hashlib.sha256("\n".join([extra, *(digest(p) for p in inputs)]).encode()).hexdigest()


def same_marker(path, value):
    try:
        return path.read_text(encoding="utf-8").strip() == value
    except FileNotFoundError:
        return False


def ensure_python(windows, env, cpu):
    venv = VENV.with_name("venv-cpu") if cpu else VENV
    exe = venv / ("Scripts/python.exe" if windows else "bin/python")
    if not exe.is_file():
        print(f"Creating Python virtual environment ({venv.relative_to(ROOT)})...", flush=True)
        try:
            run(sys.executable, "-m", "venv", venv, env=env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Failed to create the venv. On Ubuntu/Debian, install python3-venv "
                               "(or python3.X-venv for your Python version), then retry.") from exc
    try:
        identity = run(exe, "-c",
                       "import sys; assert sys.version_info >= (3,10) and sys.prefix != sys.base_prefix;"
                       "print(sys.version); print(sys.prefix)", env=env, capture=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Existing venv is invalid: {venv}. Rename only that folder and rerun.") from exc
    requirements = ROOT / "engine/requirements.txt"
    marker = venv / ".visionforge-requirements.sha256"
    key = fingerprint([requirements], identity + f"cpu={cpu}")
    if not same_marker(marker, key):
        print("Installing dependencies inside the Python venv...", flush=True)
        # An interrupted venv creation may leave the interpreter without pip.
        if subprocess.run([str(exe), "-m", "pip", "--version"], env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            try:
                run(exe, "-m", "ensurepip", "--upgrade", env=env)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError("pip is unavailable in this venv. On Ubuntu/Debian install "
                                   "python3-venv (or python3.X-venv), then retry.") from exc
        if cpu and platform.system() != "Darwin":
            run(exe, "-m", "pip", "--isolated", "install", "--index-url",
                "https://download.pytorch.org/whl/cpu", "torch", "torchvision", env=env)
        run(exe, "-m", "pip", "--isolated", "install", "-r", requirements, env=env)
        run(exe, "-m", "pip", "--isolated", "check", env=env)
        marker.write_text(key + "\n", encoding="utf-8")
    return exe


def installer_env(source):
    env = source.copy()
    for key in tuple(env):
        if key.upper() in {"PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE", "VIRTUAL_ENV",
                          "NODE_PATH", "NODE_OPTIONS", "NODE_USE_SYSTEM_CA", "NODE_TLS_REJECT_UNAUTHORIZED",
                          "NPM_CONFIG_GLOBAL", "NPM_CONFIG_PREFIX", "NPM_CONFIG_STRICT_SSL",
                          "ELECTRON_OVERRIDE_DIST_PATH", "ELECTRON_SKIP_BINARY_DOWNLOAD",
                          "ELECTRON_RUN_AS_NODE", "VITE_DEV_SERVER_URL"}:
            env.pop(key)
    env["PYTHONNOUSERSITE"] = "1"
    env["npm_config_cache"] = str(STATE / "npm-cache")
    env["electron_config_cache"] = str(STATE / "electron-cache")
    # Node 24.11 reads the OS trust store in addition to the bundled roots.
    # Leave an explicitly provided NODE_EXTRA_CA_CERTS bundle available.
    env["NODE_USE_SYSTEM_CA"] = "1"
    env["npm_config_strict_ssl"] = "true"
    return env


def electron_ready(node, env):
    result = subprocess.run(
        [str(node), "-e", "const fs=require('node:fs');"
         "process.exit(fs.statSync(require('electron')).isFile() ? 0 : 1)"],
        cwd=ROOT / "apps/desktop", env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Describe the install plan without writing or downloading")
    mode.add_argument("--setup-only", action="store_true", help="Install dependencies without starting the app")
    parser.add_argument("--cpu", action="store_true", help="Use a separate venv with CPU PyTorch wheels")
    args = parser.parse_args(argv)
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10+ is required; Python 3.12 is recommended.")
    system, machine = platform.system(), platform.machine()
    tag, filename, checksum = node_asset(system, machine)
    windows = system == "Windows"
    print(f"{system} {machine} | Python {platform.python_version()} | local Node.js {NODE_VERSION}", flush=True)
    if args.check:
        print("Configuration check only: no package changes, downloads or app launch.")
        return 0
    STATE.mkdir(exist_ok=True)
    env = installer_env(os.environ)
    node, npm = ensure_node(tag, filename, checksum, windows)
    actual = run(node, "--version", env=env, capture=True).strip()
    if actual != f"v{NODE_VERSION}":
        raise RuntimeError(f"Local Node.js version does not match: {actual}. Check {node}.")
    env["PATH"] = str(node.parent) + os.pathsep + env.get("PATH", "")
    exe = ensure_python(windows, env, args.cpu)
    marker = ROOT / "node_modules/.visionforge-npm.sha256"
    inputs = [ROOT / p for p in ("package.json", "package-lock.json", "apps/desktop/package.json")]
    inputs += sorted(ROOT.glob("shared/*/package.json"))
    key = fingerprint(inputs, f"{tag}|{run(node, npm, '--version', env=env, capture=True).strip()}")
    if not same_marker(marker, key) or not electron_ready(node, env):
        print("Installing JavaScript dependencies into the project (npm ci)...", flush=True)
        try:
            run(node, npm, "ci", "--include=dev", "--no-global", "--ignore-scripts=false",
                "--cache", STATE / "npm-cache", env=env)
        except subprocess.CalledProcessError:
            print("If the Electron download reports an untrusted certificate, check your network "
                  "and OS trust store, or supply a trusted PEM via NODE_EXTRA_CA_CERTS. "
                  "Do not disable TLS verification.", file=sys.stderr)
            raise
        if not electron_ready(node, env):
            raise RuntimeError("npm finished but the project-local Electron executable is missing.")
        marker.write_text(key + "\n", encoding="utf-8")
    if not args.setup_only:
        env["VISIONFORGE_PYTHON"] = str(exe)
        env["VISIONFORGE_ENGINE_CWD"] = str(ROOT)
        env["VISIONFORGE_EXTERNAL_ENGINE"] = "1"
        if system == "Linux" and os.geteuid() == 0:
            print("Use a regular user in a graphical session to start VisionForge; "
                  "--setup-only installs without opening a window.", file=sys.stderr)
        print("Starting the VisionForge desktop window...", flush=True)
        run(node, npm, "run", "dev", env=env)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except subprocess.CalledProcessError as exc:
        if exc.stderr:
            print(exc.stderr.strip(), file=sys.stderr)
        print(f"Installation/launch stopped (exit {exc.returncode}). See the error above and run again after correcting it.", file=sys.stderr)
        sys.exit(1)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"VisionForge: {exc}", file=sys.stderr)
        sys.exit(1)

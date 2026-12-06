"""Portable installer entry point, usable without Git or a project checkout."""
import argparse
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

REPO = "eduardodutragoncalves/visionforge"
RELEASE = Path(__file__).resolve().parent.parent / "visionforge-release.txt"
STAMP = ".visionforge-source"
MAX_ZIP = 150 * 1024 * 1024
MAX_EXPANDED = 400 * 1024 * 1024


def extract_project(archive, target):
    target.mkdir()
    with zipfile.ZipFile(archive) as zipped:
        entries = zipped.infolist()
        if len(entries) > 10000 or sum(item.file_size for item in entries) > MAX_EXPANDED:
            raise RuntimeError("Project archive is larger than expected.")
        source_root = None
        for item in entries:
            parts = PurePosixPath(item.filename).parts
            if (not parts or any(p in (".", "..") or "\\" in p or ":" in p for p in parts)
                    or not parts[0].startswith("visionforge-")):
                raise RuntimeError("Invalid project archive path.")
            if source_root not in (None, parts[0]):
                raise RuntimeError("Project archive has multiple roots.")
            source_root = parts[0]
            mode = item.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise RuntimeError("Project archive contains a symbolic link.")
            dest = target.joinpath(*parts[1:])
            if item.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                if not parts[1:]:
                    raise RuntimeError("Unexpected file at archive root.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(item) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)
                if os.name != "nt" and (mode & 0o111):
                    dest.chmod(0o755)
    if not all((target / name).is_file() for name in (
        "scripts/install_visionforge.py", "package-lock.json", "engine/requirements.txt",
    )):
        raise RuntimeError("This revision does not contain the isolated VisionForge installer. Use a newer kit.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path.home() / "VisionForge",
                        help="Folder to create (default: VisionForge inside your home folder)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Show the install plan without downloads or writes")
    modes.add_argument("--download-only", action="store_true", help="Download and verify the project without installing dependencies")
    modes.add_argument("--setup-only", action="store_true", help="Install without starting the desktop app")
    parser.add_argument("--cpu", action="store_true", help="Use a separate venv with CPU PyTorch wheels")
    args = parser.parse_args(argv)
    if sys.version_info < (3, 10):
        raise RuntimeError("Install Python 3.10+ with venv first (3.12 recommended).")
    content = RELEASE.read_text(encoding="ascii").split()
    if (len(content) != 2 or not re.fullmatch("[0-9a-f]{40}", content[0])
            or not re.fullmatch("[0-9a-f]{64}", content[1])):
        raise RuntimeError("Invalid release metadata. Extract a fresh copy of the installer kit.")
    ref, expected = content
    target = args.dest.expanduser().absolute()
    if args.check:
        print(f"VisionForge revision {ref[:12]} → {target} (read-only check)")
        return 0
    if target.is_symlink():
        raise RuntimeError(f"Destination is a symbolic link: {target}. Choose a new folder.")
    if target.exists():
        stamp = target / STAMP
        if not stamp.is_file() or stamp.read_text(encoding="ascii").strip() != ref:
            raise RuntimeError(f"{target} already exists and was not installed by this kit revision. "
                               "Use --dest for a new folder; nothing was replaced.")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading VisionForge from GitHub into {target}...", flush=True)
        with tempfile.TemporaryDirectory(prefix=".visionforge-download-", dir=target.parent) as tmp:
            tmp = Path(tmp)
            archive = tmp / "release.zip"
            sha, size = hashlib.sha256(), 0
            url = f"https://codeload.github.com/{REPO}/zip/{ref}"
            with urllib.request.urlopen(url, timeout=45) as response, archive.open("xb") as file:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_ZIP:
                        raise RuntimeError("Project archive exceeds the download limit.")
                    sha.update(chunk)
                    file.write(chunk)
            if sha.hexdigest() != expected:
                raise RuntimeError("GitHub archive SHA-256 does not match this kit; nothing was replaced.")
            stage = tmp / "project"
            extract_project(archive, stage)
            (stage / STAMP).write_text(ref + "\n", encoding="ascii")
            if target.exists() or target.is_symlink():
                raise RuntimeError("The destination appeared during the download; refusing to replace it.")
            stage.rename(target)
    if args.download_only:
        print(f"Verified VisionForge checkout at {target}")
        return 0
    script = target / "scripts/install_visionforge.py"
    return subprocess.call([sys.executable, "-I", str(script), *(["--setup-only"] if args.setup_only else []),
                            *(["--cpu"] if args.cpu else [])],
                           cwd=target)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"VisionForge: {exc}", file=sys.stderr)
        sys.exit(1)

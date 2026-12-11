"""The Engine and the monorepo share a release version."""

import json
from pathlib import Path


def _read_version() -> str:
    manifest = Path(__file__).resolve().parents[2] / "package.json"
    try:
        version = json.loads(manifest.read_text(encoding="utf-8"))["version"]
        return version if isinstance(version, str) and version else "unknown"
    except (KeyError, TypeError, ValueError, OSError):
        return "unknown"


VISIONFORGE_VERSION = _read_version()

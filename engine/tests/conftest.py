"""Shared test fixtures for the VisionForge engine.

Isolation is enforced in two layers, because the engine resolves several paths at
*import* time rather than at call time:

1. Module level (below): `VISIONFORGE_WORKSPACE` and `VISIONFORGE_DB_PATH` are
   pointed at a throwaway directory *before* any `engine.*` import. This matters
   because `engine.io.paths` computes `WORKSPACE_ROOT` as a module constant and
   `engine.main` opens a log file on import. Without this, merely importing the
   engine writes into the real 22 GB `workspace/`.

2. Per test (`isolated_workspace`): the import-time constants are monkeypatched to
   a fresh `tmp_path`, so no test can observe another test's state.

Layer 2 has to reach into module-level constants (`paths.WORKSPACE_ROOT`,
`sqlite_cache_service._DB_PATH`, `orchestrator.workspace_root`). That awkwardness
is a symptom of the import-time path capture, not of the tests — it goes away as
those constants become call-time lookups.
"""

import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# --- Layer 1: must run before any `engine.*` import -------------------------
_IMPORT_TIME_WORKSPACE = Path(tempfile.mkdtemp(prefix="visionforge-tests-import-"))
os.environ["VISIONFORGE_WORKSPACE"] = str(_IMPORT_TIME_WORKSPACE)
os.environ["VISIONFORGE_DB_PATH"] = str(_IMPORT_TIME_WORKSPACE / "visionforge.db")
os.environ["VISIONFORGE_LOG_PATH"] = str(_IMPORT_TIME_WORKSPACE / "engine.log")
# Keep the orchestrator from probing for GPUs (spawns `nvidia-smi`) during import.
os.environ["VISIONFORGE_MAX_CONCURRENT_RUNS"] = "1"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from engine.db import bootstrap_database  # noqa: E402
from engine.io import manifests, paths  # noqa: E402
from engine.services import sqlite_cache_service as cache_module  # noqa: E402


@pytest.fixture
def isolated_workspace(tmp_path, monkeypatch):
    """Point every engine path lookup at a fresh workspace and bootstrap its DB."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = workspace / "visionforge.db"

    monkeypatch.setenv("VISIONFORGE_WORKSPACE", str(workspace))
    monkeypatch.setenv("VISIONFORGE_DB_PATH", str(db_path))

    # `paths.WORKSPACE_ROOT` is a module constant resolved at import time; every
    # `paths.get_*` helper reads it, so patching the global redirects all of them.
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", workspace)

    # Both modules cache "schema already created" per process; each test gets a
    # brand-new database, so that memo has to be cleared.
    monkeypatch.setattr(cache_module, "_SCHEMA_READY", False)
    monkeypatch.setattr(manifests, "_SCHEMA_READY", False)

    # The orchestrator singleton snapshots the workspace root in its constructor.
    from engine.orchestrator import orchestrator

    monkeypatch.setattr(orchestrator, "workspace_root", str(workspace))

    bootstrap_database()
    return workspace


@pytest.fixture
def client(isolated_workspace):
    """FastAPI client bound to an isolated workspace.

    Deliberately constructed without the `with` block: entering the context would
    run the app lifespan, which starts the orchestrator dispatcher and a heartbeat
    that shells out to `nvidia-smi` every 2 seconds. The DB bootstrap that lifespan
    would perform is already done by `isolated_workspace`.
    """
    from engine.main import app

    return TestClient(app)


@pytest.fixture
def project(client):
    """A created project, returned as the API represents it."""
    response = client.post("/projects", json={
        "name": "Test Project",
        "description": "characterization fixture",
        "analysis_type": "classification",
    })
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def sample_images(tmp_path):
    """Three small on-disk JPEGs usable as dataset ingestion input."""
    from PIL import Image

    source_dir = tmp_path / "source_images"
    source_dir.mkdir()
    created = []
    for index, color in enumerate([(220, 40, 40), (40, 220, 40), (40, 40, 220)]):
        image_path = source_dir / f"sample_{index}.jpg"
        Image.new("RGB", (64, 48), color).save(image_path, format="JPEG")
        created.append(str(image_path))
    return created

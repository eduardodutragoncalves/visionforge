"""Shared setup for the feature tests in this folder.

These tests pick their workspace and database inside each `setUp` (by patching
`paths.WORKSPACE_ROOT` and/or `VISIONFORGE_DB_PATH`), so a fixture cannot
bootstrap the database up front. Datasets live in relational tables created by
migrations; the autouse fixture below runs those migrations the first time a
repository opens a given database file.
"""

import contextlib
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Before any `engine.*` import: never let a test touch the real workspace or DB.
_IMPORT_TIME_WORKSPACE = Path(tempfile.mkdtemp(prefix="visionforge-feature-tests-"))
os.environ.setdefault("VISIONFORGE_WORKSPACE", str(_IMPORT_TIME_WORKSPACE))
os.environ.setdefault("VISIONFORGE_LOG_PATH", str(_IMPORT_TIME_WORKSPACE / "engine.log"))
os.environ.setdefault("VISIONFORGE_MAX_CONCURRENT_RUNS", "1")

import pytest  # noqa: E402

from engine.db import bootstrap_database  # noqa: E402
from engine.db.repositories import base  # noqa: E402
from engine.io import manifests  # noqa: E402


@pytest.fixture(autouse=True)
def bootstrap_each_database(monkeypatch):
    ready = set()
    original = base.BaseRepository.connection

    @contextlib.contextmanager
    def connection(self):
        db_path = self.db_path
        if db_path not in ready:
            ready.add(db_path)
            bootstrap_database()
        with original(self) as conn:
            yield conn

    monkeypatch.setattr(base.BaseRepository, "connection", connection)
    # Unless a test picks its own database, keep it inside that test's (patched)
    # workspace -- never one shared with other tests via an inherited env var.
    monkeypatch.delenv("VISIONFORGE_DB_PATH", raising=False)
    # Each test gets a fresh database; forget the per-process "table exists" memo.
    monkeypatch.setattr(manifests, "_SCHEMA_READY", False)

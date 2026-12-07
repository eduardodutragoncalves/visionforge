"""Upgrade path v2 -> latest: migration 0005 expands dataset JSON blobs into tables.

This is exactly what an existing install goes through on its first start with the
relational schema, so it is tested from a real v2 database rather than by calling
the migration in isolation.

Regression: one malformed blob (duplicate class/image ids, a null label, a box
missing a coordinate) raised inside the migration transaction. `bootstrap_database`
then failed -- and the engine refused to start -- on every boot.
"""

import json
import shutil
from datetime import datetime

import pytest

from engine.db import connect
from engine.db.migrator import _migrations_dir, apply_pending_migrations
from engine.db.repositories.dataset_repository import DatasetRepository


@pytest.fixture
def v2_db(isolated_workspace, tmp_path):
    """A database migrated only up to version 2 (json_documents era)."""
    early = tmp_path / "early_migrations"
    early.mkdir()
    for name in ("0001_initial_schema.sql", "0002_json_documents.sql"):
        shutil.copy(_migrations_dir() / name, early / name)

    db_path = tmp_path / "legacy.db"
    with connect(db_path) as conn:
        apply_pending_migrations(conn, migrations_dir=early)
    return db_path


def _store_blob(db_path, project_id, blob):
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO json_documents (path, payload_json, schema_name, updated_at) VALUES (?, ?, ?, ?)",
            (f"projects/{project_id}/dataset.json", json.dumps(blob), "dataset", datetime.utcnow().isoformat()),
        )
        conn.commit()


def _upgrade(db_path):
    with connect(db_path) as conn:
        return apply_pending_migrations(conn)


def _image(image_id, labels=(), boxes=(), split="train"):
    return {
        "id": image_id,
        "path": f"/data/{image_id}.jpg",
        "split": split,
        "labels": list(labels),
        "boxes": list(boxes),
        "detection_done": bool(boxes),
        "is_augmented": False,
        "augmentation_source_id": None,
    }


def _blob(project_id, images, classes, task="classification"):
    return {
        "id": f"dataset_{project_id}",
        "project_id": project_id,
        "root_path": f"/ws/projects/{project_id}/dataset",
        "task": task,
        "format": "yolo",
        "classes": classes,
        "images": images,
        "sources": [{"type": "files", "path": "/src", "added_at": "2026-01-01T00:00:00"}],
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-02T00:00:00",
    }


def test_clean_blob_round_trips_through_the_upgrade(v2_db):
    classes = [{"id": 0, "name": "cat", "color": "#f00"}, {"id": 1, "name": "dog", "color": "#0f0"}]
    images = [
        _image("a", labels=[0]),
        _image("b", labels=[1], split="val"),
        _image("c", boxes=[{"class_id": 1, "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.3}]),
    ]
    _store_blob(v2_db, "p_clean", _blob("p_clean", images, classes))

    applied = _upgrade(v2_db)

    assert [m.version for m in applied][-1] == max(m.version for m in applied)
    loaded = DatasetRepository(v2_db).load("p_clean")
    assert loaded["task"] == "classification"
    assert loaded["root_path"] == "/ws/projects/p_clean/dataset"
    assert loaded["classes"] == classes
    by_id = {image["id"]: image for image in loaded["images"]}
    assert [image["id"] for image in loaded["images"]] == ["a", "b", "c"], "order preserved"
    assert by_id["a"]["labels"] == [0]
    assert by_id["b"]["split"] == "val"
    assert by_id["c"]["boxes"] == [{"class_id": 1, "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.3}]
    assert len(loaded["sources"]) == 1


def test_malformed_values_are_cleaned_instead_of_aborting(v2_db):
    classes = [
        {"id": 0, "name": "cat"},
        {"id": 0, "name": "cat-duplicate"},  # duplicate id: first wins
        {"name": "no-id"},
    ]
    images = [
        _image("a", labels=[0, None, "x"]),  # null / non-numeric labels dropped
        _image("a", labels=[0]),  # duplicate image id: first wins
        _image("b", boxes=[
            {"class_id": 0, "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1},
            {"class_id": 0, "y": 0.2, "w": 0.2, "h": 0.2},  # missing x: dropped
        ]),
    ]
    _store_blob(v2_db, "p_messy", _blob("p_messy", images, classes, task="detection"))

    _upgrade(v2_db)

    loaded = DatasetRepository(v2_db).load("p_messy")
    assert [c["name"] for c in loaded["classes"]] == ["cat"]
    assert [image["id"] for image in loaded["images"]] == ["a", "b"]
    by_id = {image["id"]: image for image in loaded["images"]}
    assert by_id["a"]["labels"] == [0]
    assert len(by_id["b"]["boxes"]) == 1
    assert by_id["b"]["boxes"][0]["x"] == pytest.approx(0.1)


def test_an_unimportable_blob_is_skipped_and_the_rest_still_migrate(v2_db):
    """A blob that cannot be expanded must not block the engine from starting."""
    _store_blob(v2_db, "p_good", _blob("p_good", [_image("a", labels=[0])], [{"id": 0, "name": "cat"}]))
    broken = _blob("p_broken", [], [])
    broken["images"] = 12345  # not iterable
    _store_blob(v2_db, "p_broken", broken)

    _upgrade(v2_db)  # must not raise

    repo = DatasetRepository(v2_db)
    assert repo.load("p_good") is not None
    assert repo.exists("p_broken") is False
    with connect(v2_db) as conn:
        version = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
        kept = conn.execute(
            "SELECT 1 FROM json_documents WHERE path = 'projects/p_broken/dataset.json'"
        ).fetchone()
    assert version >= 5, "the schema upgrade completed"
    assert kept is not None, "the unimported blob is kept for later adoption"


def test_upgrade_is_idempotent(v2_db):
    _store_blob(v2_db, "p1", _blob("p1", [_image("a", labels=[0])], [{"id": 0, "name": "cat"}]))
    _upgrade(v2_db)

    assert _upgrade(v2_db) == []
    assert len(DatasetRepository(v2_db).load("p1")["images"]) == 1


def test_0003_only_rewrites_keys_under_this_exact_workspace(v2_db, isolated_workspace):
    """LIKE matched case-insensitively and treated `_`/`%` as wildcards."""
    root = isolated_workspace.resolve().as_posix()
    inside = f"{root}/projects/p1/project.json"
    # Same path with different case, and with an `_` of the root swapped for another
    # character (which LIKE's `_` wildcard matched) -- both are other directories.
    assert "_" in root, "pytest tmp paths contain the test name, hence underscores"
    other_case = f"{root.upper()}/projects/p1/project.json"
    lookalike = f"{root.replace('_', 'X', 1)}/projects/p1/project.json"
    with connect(v2_db) as conn:
        for key in (inside, other_case, lookalike):
            conn.execute(
                "INSERT INTO json_documents (path, payload_json, schema_name, updated_at) VALUES (?, '{}', NULL, 'now')",
                (key,),
            )
        conn.commit()

    _upgrade(v2_db)

    with connect(v2_db) as conn:
        keys = {row[0] for row in conn.execute("SELECT path FROM json_documents")}
    assert "projects/p1/project.json" in keys
    assert other_case in keys and lookalike in keys, "foreign keys must be left untouched"

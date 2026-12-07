"""Class merging, the class-id high-water mark and labeled-import source metadata
survive the relational store (they were blob-only fields before migration 0006)."""

import json
import shutil
from datetime import datetime
from importlib import util

from engine.db import connect
from engine.db.migrator import _migrations_dir, apply_pending_migrations
from engine.db.repositories.dataset_repository import DatasetRepository, dataset_repository
from engine.services.dataset_service import DatasetService


def _load_migration(name):
    spec = util.spec_from_file_location(name[:4], _migrations_dir() / name)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dataset(project_id):
    return {
        "id": f"dataset_{project_id}",
        "project_id": project_id,
        "root_path": "",
        "task": "detection",
        "format": "yolo",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
        "next_class_id": 9,
        "sources": [
            {"type": "directory", "path": "/in", "added_at": "t0"},
            {
                "type": "file",
                "path": "/in/set.zip",
                "added_at": "t1",
                "labeled_dataset": {"name": "set.zip", "format": "yolo", "image_count": 1, "box_count": 2},
            },
        ],
        "classes": [
            {"id": 2, "name": "ball"},
            {"id": 8, "name": "person", "color": "#123456", "merged_from": [{"id": 0, "name": "player"}]},
        ],
        "images": [{
            "id": "img", "path": "/in/a.jpg", "split": "unassigned", "labels": [],
            "boxes": [{"class_id": 8, "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}],
            "detection_done": True, "is_augmented": False, "augmentation_source_id": None,
        }],
    }


def test_new_fields_round_trip_through_the_tables(isolated_workspace):
    dataset_repository.replace("p", _dataset("p"))
    loaded = dataset_repository.load("p")

    assert loaded["next_class_id"] == 9
    assert loaded["classes"] == _dataset("p")["classes"]
    assert loaded["sources"] == _dataset("p")["sources"]
    assert dataset_repository.get_classes("p") == loaded["classes"]


def test_label_and_box_edits_on_a_merged_class_id_land_on_its_target(isolated_workspace):
    dataset_repository.replace("p", _dataset("p"))
    service = DatasetService()

    image = service.update_image_boxes("p", "img", [{"class_id": 0, "x": 0.5, "y": 0.5, "w": 0.1, "h": 0.1}])
    assert [box["class_id"] for box in image["boxes"]] == [8]

    image = service.update_image_labels("p", "img", [0, 2])
    assert image["labels"] == [2, 8]


def test_new_class_never_reuses_a_retired_id(isolated_workspace):
    dataset_repository.replace("p", _dataset("p"))

    updated = DatasetService().update_classes("p", [
        {"id": 2, "name": "ball"},
        {"id": 8, "name": "person"},
        {"name": "referee"},
    ])

    assert updated["classes"][-1]["id"] == 9
    assert dataset_repository.load("p")["next_class_id"] == 10
    # Saving the list keeps the merge history of an existing class.
    assert updated["classes"][1]["merged_from"] == [{"id": 0, "name": "player"}]


def test_0006_copies_blob_only_fields_into_an_already_backfilled_database(isolated_workspace, tmp_path):
    early = tmp_path / "early"
    early.mkdir()
    for migration in sorted(_migrations_dir().iterdir()):
        if migration.name[:4].isdigit() and int(migration.name[:4]) <= 5:
            shutil.copy(migration, early / migration.name)

    db_path = tmp_path / "v5.db"
    blob = _dataset("p")
    with connect(db_path) as conn:
        apply_pending_migrations(conn, migrations_dir=early)
        conn.execute(
            "INSERT INTO json_documents (path, payload_json, schema_name, updated_at) VALUES (?, ?, ?, ?)",
            ("projects/p/dataset.json", json.dumps(blob), "dataset", datetime.utcnow().isoformat()),
        )
        conn.commit()
    with connect(db_path) as conn:
        # 0005 ran on an empty DB; replay its backfill now that a blob exists, as an
        # install upgraded before 0006 would have it: rows without the new fields.
        _load_migration("0005_backfill_datasets_from_json.py").apply(conn)
        conn.commit()

    with connect(db_path) as conn:
        applied = apply_pending_migrations(conn)
    assert 6 in [migration.version for migration in applied]

    loaded = DatasetRepository(db_path).load("p")
    assert loaded["next_class_id"] == 9
    assert loaded["classes"][1]["merged_from"] == [{"id": 0, "name": "player"}]
    assert loaded["sources"][1]["labeled_dataset"]["box_count"] == 2

    # Idempotent: a second pass changes nothing.
    with connect(db_path) as conn:
        _load_migration("0006_dataset_class_merges_and_source_metadata.py").apply(conn)
        conn.commit()
    assert DatasetRepository(db_path).load("p") == loaded

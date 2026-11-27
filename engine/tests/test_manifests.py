"""Unit tests for the manifest persistence layer.

These assert the *contract* (save -> load round-trip, schema validation, deletion)
rather than the storage key format, so Fase 2 can change how documents are keyed
in `json_documents` without rewriting the suite.

`test_lost_marker_file_hides_a_stored_manifest` is different: it pins down the
data-loss hazard described in the plan, and is expected to change when the
touch-marker shim is removed.
"""

import pytest

from engine.io import manifests, paths


def test_save_and_load_roundtrip(isolated_workspace):
    target = paths.get_project_dir("p1") / "project.json"
    payload = {"id": "p1", "name": "Demo", "created_at": "2026-01-01T00:00:00", "nested": {"a": [1, 2]}}

    manifests.save_manifest(target, payload)

    assert manifests.load_manifest(target) == payload


def test_manifest_exists_is_false_before_save(isolated_workspace):
    assert manifests.manifest_exists(paths.get_project_dir("nope") / "project.json") is False


def test_manifest_exists_is_true_after_save(isolated_workspace):
    target = paths.get_project_dir("p1") / "project.json"
    manifests.save_manifest(target, {"id": "p1"})
    assert manifests.manifest_exists(target) is True


def test_load_missing_manifest_raises(isolated_workspace):
    with pytest.raises(FileNotFoundError):
        manifests.load_manifest(paths.get_project_dir("ghost") / "project.json")


def test_save_overwrites_previous_payload(isolated_workspace):
    target = paths.get_project_dir("p1") / "project.json"
    manifests.save_manifest(target, {"id": "p1", "name": "before"})
    manifests.save_manifest(target, {"id": "p1", "name": "after"})

    assert manifests.load_manifest(target) == {"id": "p1", "name": "after"}


def test_update_manifest_merges_keys(isolated_workspace):
    target = paths.get_project_dir("p1") / "project.json"
    manifests.save_manifest(target, {"id": "p1", "name": "Demo", "keep": True})

    result = manifests.update_manifest(target, {"name": "Renamed"})

    assert result == {"id": "p1", "name": "Renamed", "keep": True}
    assert manifests.load_manifest(target)["name"] == "Renamed"


def test_delete_manifest_removes_the_document(isolated_workspace):
    target = paths.get_project_dir("p1") / "project.json"
    manifests.save_manifest(target, {"id": "p1"})

    manifests.delete_manifest(target)

    assert manifests.manifest_exists(target) is False


def test_delete_manifests_under_removes_a_whole_subtree(isolated_workspace):
    run_dir = paths.get_run_dir("p1", "run_a")
    manifests.save_manifest(run_dir / "run.json", {"id": "run_a"})
    manifests.save_manifest(run_dir / "nested" / "meta.json", {"id": "nested"})
    sibling = paths.get_run_dir("p1", "run_b") / "run.json"
    manifests.save_manifest(sibling, {"id": "run_b"})

    manifests.delete_manifests_under(run_dir)

    assert manifests.manifest_exists(run_dir / "run.json") is False
    assert manifests.manifest_exists(run_dir / "nested" / "meta.json") is False
    assert manifests.manifest_exists(sibling) is True, "sibling runs must survive"


# --- schema validation ------------------------------------------------------

def test_save_with_schema_accepts_valid_payload(isolated_workspace):
    target = paths.get_project_dir("p1") / "project.json"
    manifests.save_manifest(
        target,
        {"id": "p1", "name": "Valid", "created_at": "2026-01-01T00:00:00"},
        "project",
    )
    assert manifests.load_manifest(target)["name"] == "Valid"


def test_save_with_schema_rejects_missing_required_field(isolated_workspace):
    target = paths.get_project_dir("p1") / "project.json"

    with pytest.raises(ValueError, match="Invalid project"):
        manifests.save_manifest(target, {"id": "p1"}, "project")


def test_rejected_payload_is_not_persisted(isolated_workspace):
    target = paths.get_project_dir("p1") / "project.json"

    with pytest.raises(ValueError):
        manifests.save_manifest(target, {"id": "p1"}, "project")

    assert manifests.manifest_exists(target) is False


# --- known hazard -----------------------------------------------------------

def test_lost_marker_file_hides_a_stored_manifest(isolated_workspace):
    """Documents the data-loss hazard the touch-marker shim creates today.

    Manifests live in SQLite, but zero-byte marker files on disk keep `.exists()`
    working for the ~15 call sites that check the filesystem directly. Delete the
    marker and those call sites conclude the manifest is gone -- while the real
    payload is still in the database, about to be overwritten by a fresh default.

    Note `manifests.manifest_exists()` recreates the marker and answers correctly;
    it is only the direct `Path.exists()` checks that are fooled.
    """
    target = paths.get_dataset_manifest_path("p1")
    manifests.save_manifest(target, {"id": "dataset_p1", "images": [{"id": "img1"}]})
    assert target.exists(), "a marker file is written alongside the SQLite payload"

    target.unlink()

    # What a direct `.exists()` caller sees -- the manifest looks absent...
    assert target.exists() is False
    # ...but the payload was never lost.
    assert manifests.load_manifest(target)["images"] == [{"id": "img1"}]
    # And the supported accessor restores the marker.
    assert manifests.manifest_exists(target) is True
    assert target.exists() is True


def test_losing_a_marker_file_must_not_destroy_the_dataset(isolated_workspace):
    """Regression: a deleted zero-byte marker used to wipe every label in the dataset.

    `DatasetService._load_or_create_dataset` gated on `manifest_path.exists()`. When
    the marker was gone -- an rsync that skips empty files, a cloud sync, a disk
    cleanup -- it concluded there was no dataset, built an empty one, and saved it
    over the real payload in SQLite. Annotation work was lost with no error raised.

    Two things fixed it: the existence check now goes through
    `manifests.manifest_exists()` instead of the filesystem, and dataset contents
    moved into relational tables, where a stray marker file cannot affect them.
    """
    from engine.services.dataset_service import dataset_service

    dataset = dataset_service._load_or_create_dataset("p1")
    dataset["images"] = [{
        "id": "img1",
        "path": "/somewhere/a.jpg",
        "split": "unassigned",
        "labels": [7],
        "boxes": [],
        "detection_done": False,
        "is_augmented": False,
        "augmentation_source_id": None,
    }]
    dataset_service._save_dataset("p1", dataset)

    marker = paths.get_dataset_manifest_path("p1")
    if marker.exists():
        marker.unlink()

    assert dataset_service.get_dataset("p1")["images"][0]["labels"] == [7]

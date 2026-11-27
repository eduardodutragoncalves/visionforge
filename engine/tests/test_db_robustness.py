"""Failure-mode tests for the SQLite layer: transient errors, concurrency, cleanup."""

import json
import sqlite3
import threading

import pytest

from engine.db.repositories import base as base_module
from engine.db.repositories.dataset_repository import DatasetRepository
from engine.io import manifests, paths


class _LockedConnect:
    """Stand-in for `connect` that fails like a busy database."""

    def __call__(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")


# --- a transient read error must not look like "document missing" -----------

def test_db_error_on_read_propagates_instead_of_serving_stale_legacy_json(isolated_workspace, monkeypatch):
    """Regression: the error was swallowed, so `load_manifest` fell back to the
    stale on-disk JSON *and upserted it over the real row* -- permanent data loss."""
    manifest_path = paths.get_project_dir("abcd1234") / "project.json"
    manifests.save_manifest(manifest_path, {"name": "NEW"})
    # A pre-migration file whose bytes were never truncated (touch() keeps them).
    manifest_path.write_text(json.dumps({"name": "OLD"}))

    # A scoped patch: `monkeypatch.undo()` would also revert the workspace fixture.
    with monkeypatch.context() as scoped:
        scoped.setattr(manifests, "connect", _LockedConnect())
        with pytest.raises(sqlite3.OperationalError):
            manifests.load_manifest(manifest_path)
        with pytest.raises(sqlite3.OperationalError):
            manifests.manifest_exists(manifest_path)

    assert manifests.load_manifest(manifest_path) == {"name": "NEW"}


def test_db_error_does_not_reset_dataset_versions(isolated_workspace, monkeypatch):
    """Regression: a failed read returned the default `{"versions": []}`, and the
    next save erased every dataset version."""
    from engine.services.dataset_version_service import dataset_version_service

    versions_path = paths.get_dataset_versions_manifest_path("abcd1234")
    manifests.save_manifest(versions_path, {"project_id": "abcd1234", "versions": [{"id": "v1"}]})

    def failing_load(_path):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as scoped:
        scoped.setattr(manifests, "load_manifest", failing_load)
        with pytest.raises(sqlite3.OperationalError):
            dataset_version_service._load_manifest("abcd1234")

    assert [v["id"] for v in dataset_version_service.list_versions("abcd1234")] == ["v1"]


def test_corrupt_versions_payload_still_falls_back_to_default(isolated_workspace):
    from engine.services.dataset_version_service import dataset_version_service

    versions_path = paths.get_dataset_versions_manifest_path("abcd1234")
    manifests.save_manifest(versions_path, {"project_id": "abcd1234", "versions": "not-a-list"})

    assert dataset_version_service._load_manifest("abcd1234")["versions"] == []


# --- concurrent writers --------------------------------------------------------

def _seed_dataset(repo, project_id, image_count):
    repo.replace(project_id, {
        "id": f"dataset_{project_id}",
        "project_id": project_id,
        "root_path": "",
        "task": "classification",
        "format": "yolo",
        "classes": [{"id": 0, "name": "a"}, {"id": 1, "name": "b"}],
        "images": [
            {"id": f"img{i}", "path": f"/x/{i}.jpg", "split": "train", "labels": [], "boxes": []}
            for i in range(image_count)
        ],
        "sources": [],
    })


def test_concurrent_label_writes_from_many_connections_all_succeed(isolated_workspace):
    """Regression: a deferred BEGIN upgraded a stale read snapshot to a write and
    failed instantly with SQLITE_BUSY (busy_timeout cannot help that case). The
    review measured 1022/1600 failures under 8 threads; BEGIN IMMEDIATE queues."""
    repo = DatasetRepository()
    _seed_dataset(repo, "conc1234", image_count=20)

    errors = []
    barrier = threading.Barrier(6)

    def writer(worker):
        barrier.wait()
        for step in range(40):
            try:
                repo.set_image_labels("conc1234", f"img{(worker + step) % 20}", [step % 2])
            except Exception as exc:  # noqa: BLE001 - collected for the assertion
                errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []


# --- connection lifecycle -----------------------------------------------------

def test_repository_connections_are_closed_after_use(isolated_workspace, monkeypatch):
    opened = []
    real_connect = base_module.connect

    def tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(base_module, "connect", tracking_connect)
    DatasetRepository().exists("nothing")

    assert opened, "the repository should have opened a connection"
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")  # closed connections refuse to execute

"""End-to-end training smoke test: API -> orchestrator -> real `yolo_train.py`.

This is the only test that exercises the runner against the relational dataset
tables, including the dataset-version path. Regression: with a
`dataset_version_id`, the runner still demanded `dataset.json`, which projects
created after the relational migration never get -- so every versioned run
failed, and (because that check ran before the runner's try/except) without a
`train/failed` event.

Skipped where ultralytics/torch are not installed (CI installs only
requirements-test.txt). Uses the bundled `yolov8n-cls.pt`, so no download.
"""

from pathlib import Path

import pytest

pytest.importorskip("ultralytics")
pytest.importorskip("torch")

WEIGHTS = Path(__file__).resolve().parents[1] / "runners" / "yolov8n-cls.pt"
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not WEIGHTS.exists(), reason="bundled yolov8n-cls.pt weights not present"),
]


@pytest.fixture
def events(monkeypatch):
    from engine.core.events import manager

    recorded = []

    async def record(event, payload):
        recorded.append((event, dict(payload)))

    monkeypatch.setattr(manager, "broadcast", record)
    return recorded


@pytest.fixture
def labeled_project(client, tmp_path):
    from PIL import Image

    project = client.post("/projects", json={"name": "Smoke", "analysis_type": "classification"}).json()
    source = tmp_path / "smoke_images"
    source.mkdir()
    image_paths = []
    for index in range(8):
        color = (230, 30, 30) if index % 2 == 0 else (30, 30, 230)
        path = source / f"img_{index}.jpg"
        Image.new("RGB", (64, 64), color).save(path, format="JPEG")
        image_paths.append(str(path))
    assert client.post(
        f"/projects/{project['id']}/dataset/ingest/files", json={"paths": image_paths}
    ).status_code == 200
    client.put(f"/projects/{project['id']}/dataset/classes", json={"classes": [{"name": "red"}, {"name": "blue"}]})

    images = client.get(f"/projects/{project['id']}/dataset/images").json()
    by_name = {Path(image["path"]).name: image["id"] for image in images}
    for name, image_id in by_name.items():
        class_id = 0 if int(name.split("_")[1].split(".")[0]) % 2 == 0 else 1
        response = client.put(
            f"/projects/{project['id']}/dataset/images/{image_id}/labels", json={"labels": [class_id]}
        )
        assert response.status_code == 200, response.text
    return project


async def test_versioned_classification_training_completes(client, labeled_project, events):
    from engine.io import manifests, paths
    from engine.orchestrator import orchestrator

    project_id = labeled_project["id"]
    # The regression precondition: no dataset.json for a post-migration project.
    assert not manifests.manifest_exists(paths.get_dataset_manifest_path(project_id))

    version = client.post(
        f"/projects/{project_id}/dataset/versions/classification", json={"name": "v1", "seed": 3}
    ).json()

    response = client.post(f"/projects/{project_id}/runs", json={"config": {
        "framework": "ultralytics",
        "base_model": str(WEIGHTS),
        "epochs": 1,
        "batch_size": 4,
        "split_train": 0.5,
        "split_val": 0.5,
        "split_test": 0.0,
        "dataset_version_id": version["id"],
        "gpu_devices": ["cpu"],
    }})
    assert response.status_code == 200, response.text
    run_id = response.json()["run_id"]
    job = orchestrator.queued_jobs.pop(run_id)
    orchestrator.queued_run_ids.discard(run_id)
    while not orchestrator.queue.empty():
        orchestrator.queue.get_nowait()

    await orchestrator._run_job(job)

    run_dir = paths.get_run_dir(project_id, run_id)
    status = manifests.load_manifest(run_dir / "run.json")["status"]
    failures = [payload for name, payload in events if name == "train/failed"]
    logs_tail = (run_dir / "logs.txt").read_text()[-3000:] if (run_dir / "logs.txt").exists() else ""
    assert status == "completed", f"failures={failures}\n--- logs ---\n{logs_tail}"
    assert "Using dataset version" in logs_tail or any(
        "Using dataset version" in str(payload.get("message")) for name, payload in events if name == "train/logs"
    )
    # Only the versioned images were materialized for training.
    built = run_dir / "cls_dataset"
    assert built.exists()
    assert sum(1 for _ in built.rglob("*.jpg")) == version["selected_count"]

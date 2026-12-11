"""Training packages for Colab, Kaggle and RunPod: export, and import of the results."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from engine.services import remote_training

RESULTS_CSV = (
    "epoch,time,train/box_loss,train/cls_loss,metrics/precision(B),metrics/recall(B),"
    "metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss\n"
    "1,10.0,1.5,0.5,0.60,0.50,0.55,0.30,1.2,0.4\n"
    "2,20.0,1.0,0.4,0.80,0.70,0.75,0.45,1.0,0.3\n"
)


@pytest.fixture
def events(monkeypatch):
    from engine.core.events import manager

    recorded = []

    async def record(event, payload):
        recorded.append((event, dict(payload)))

    monkeypatch.setattr(manager, "broadcast", record)
    return recorded


@pytest.fixture
def detection_dataset(monkeypatch):
    """Stand in for the training runner: a prepared detection dataset in the staging folder."""

    def prepare(project_id, package_id, config, staging):
        root = staging / "det_dataset"
        for split, count in (("train", 3), ("val", 1)):
            for folder in ("images", "labels"):
                (root / split / folder).mkdir(parents=True)
            for index in range(count):
                (root / split / "images" / f"{split}_{index}.jpg").write_bytes(b"jpeg")
                (root / split / "labels" / f"{split}_{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        data = staging / "data.yaml"
        data.write_text(yaml.safe_dump({
            "path": str(root), "train": str(root / "train" / "images"), "val": str(root / "val" / "images"),
            "names": {0: "player", 1: "ball"}, "nc": 2,
        }))
        return {"task": "detect", "data": str(data)}

    monkeypatch.setattr(remote_training, "_prepare_dataset", prepare)


def export(client, project, **config):
    response = client.post(f"/projects/{project['id']}/remote-training/packages", json={"config": {
        "framework": "ultralytics", "base_model": "yolo26n.pt", "epochs": 2, "batch_size": 16, "img_size": 640,
        "split_train": 80, "split_val": 20, "split_test": 0, "target": "kaggle", **config,
    }})
    assert response.status_code == 200, response.text
    return response.json()


def results_archive(path, package_id, *, skip=()):
    files = {
        "vf_package.json": json.dumps({"package_id": package_id, "training": {"epochs": 999}}),
        "yolo_run/results.csv": RESULTS_CSV,
        "yolo_run/weights/best.pt": "weights",
        "yolo_run/weights/last.pt": "weights",
        "../escaped.txt": "outside",
        "other/ignored.txt": "ignored",
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            if name not in skip:
                archive.writestr(name, content)
    return path


def test_exported_package_is_self_contained(client, project, detection_dataset):
    record = export(client, project)
    assert record["images"] == {"train": 3, "val": 1}
    assert record["classes"] == ["player", "ball"]
    assert record["training"] == {"model": "yolo26n.pt", "epochs": 2, "batch": 16, "imgsz": 640}

    archive = Path(record["archive"])
    with zipfile.ZipFile(archive) as package:
        names = set(package.namelist())
        assert {"vf_package.json", "vf_train.py", "run_runpod.sh", "README.md",
                "train_colab.ipynb", "train_kaggle.ipynb",
                "dataset/train/images/train_0.jpg", "dataset/train/labels/train_0.txt",
                "dataset/val/images/val_0.jpg"} <= names
        shipped = json.loads(package.read("vf_package.json"))
        compile(package.read("vf_train.py"), "vf_train.py", "exec")
        for notebook in ("train_colab.ipynb", "train_kaggle.ipynb"):
            cells = json.loads(package.read(notebook))["cells"]
            code = "".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
            assert record["package_id"] in code and "vf_train.py" in code
            for cell in cells:
                if cell["cell_type"] == "code" and not cell["source"][0].startswith(("!", "%")):
                    compile("".join(cell["source"]), notebook, "exec")
    # Local paths and the full configuration stay on this machine.
    assert "archive" not in shipped and "config" not in shipped
    assert not list(archive.parent.glob("*.staging"))

    listed = client.get(f"/projects/{project['id']}/remote-training/packages").json()
    assert [item["package_id"] for item in listed] == [record["package_id"]]
    assert client.delete(f"/projects/{project['id']}/remote-training/packages/{record['package_id']}").status_code == 200
    assert not archive.exists()


def test_export_rejects_a_local_target(client, project, detection_dataset):
    response = client.post(f"/projects/{project['id']}/remote-training/packages", json={"config": {"target": "local"}})
    assert response.status_code == 400


async def test_imported_results_become_a_completed_run(client, project, detection_dataset, events, tmp_path):
    from engine.io import manifests, paths
    from engine.orchestrator import orchestrator

    project_id = project["id"]
    record = export(client, project, target="colab")
    archive = results_archive(tmp_path / "results.zip", record["package_id"])

    response = client.post(f"/projects/{project_id}/remote-training/results", json={"archive_path": str(archive)})
    assert response.status_code == 200, response.text
    run_id = response.json()["run_id"]
    job = orchestrator.queued_jobs.pop(run_id)
    orchestrator.queued_run_ids.discard(run_id)
    while not orchestrator.queue.empty():
        orchestrator.queue.get_nowait()
    await orchestrator._run_job(job)

    run_dir = paths.get_run_dir(project_id, run_id)
    run = manifests.load_manifest(run_dir / "run.json")
    assert run["status"] == "completed", (run_dir / "logs.txt").read_text()[-2000:]
    # The run keeps what this machine exported, not what the archive claims.
    assert run["config"]["epochs"] == 2 and run["config"]["target"] == "colab"
    assert run["final_metrics"]["map50"] == 0.75
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [(item["epoch"], item["loss"], item["val_loss"]) for item in metrics] == [(1, 2.0, 1.6), (2, 1.4, 1.3)]
    assert (run_dir / "checkpoints" / "best.pt").read_text() == "weights"
    assert not (run_dir.parent / "escaped.txt").exists() and not (run_dir / "other").exists()
    variants = [manifests.load_manifest(path) for path in paths.get_variants_dir(project_id).glob("*/variant.json")]
    assert [variant["run_id"] for variant in variants] == [run_id]

    again = client.post(f"/projects/{project_id}/remote-training/results", json={"archive_path": str(archive)})
    assert again.status_code == 409


def test_import_explains_unusable_archives(client, project, detection_dataset, tmp_path):
    url = f"/projects/{project['id']}/remote-training/results"
    record = export(client, project)

    def detail(path):
        response = client.post(url, json={"archive_path": str(path)})
        assert response.status_code == 400, response.text
        return response.json()["detail"]

    assert "results" in detail(tmp_path / "missing.zip")
    assert "choose the results file" in detail(record["archive"])
    assert "not a VisionForge results archive" in detail(results_archive(tmp_path / "other.zip", "", skip=("vf_package.json",)))
    assert "did not export" in detail(results_archive(tmp_path / "foreign.zip", "pkg_0000000000"))
    assert "did not export" in detail(results_archive(tmp_path / "bad_id.zip", "../../etc"))
    unfinished = results_archive(tmp_path / "unfinished.zip", record["package_id"], skip=("yolo_run/weights/best.pt",))
    assert "Did the training finish?" in detail(unfinished)


WEIGHTS = Path(__file__).resolve().parents[1] / "runners" / "yolov8n-cls.pt"


@pytest.mark.slow
@pytest.mark.skipif(not WEIGHTS.exists(), reason="bundled yolov8n-cls.pt weights not present")
async def test_package_trains_outside_the_engine_and_imports(client, events, tmp_path):
    pytest.importorskip("ultralytics")
    pytest.importorskip("torch")
    from PIL import Image

    from engine.io import manifests, paths
    from engine.orchestrator import orchestrator

    project = client.post("/projects", json={"name": "Remote", "analysis_type": "classification"}).json()
    source = tmp_path / "images"
    source.mkdir()
    image_paths = []
    for index in range(8):
        path = source / f"img_{index}.jpg"
        Image.new("RGB", (64, 64), (230, 30, 30) if index % 2 == 0 else (30, 30, 230)).save(path, format="JPEG")
        image_paths.append(str(path))
    assert client.post(f"/projects/{project['id']}/dataset/ingest/files", json={"paths": image_paths}).status_code == 200
    client.put(f"/projects/{project['id']}/dataset/classes", json={"classes": [{"name": "red"}, {"name": "blue"}]})
    for image in client.get(f"/projects/{project['id']}/dataset/images").json():
        label = 0 if int(Path(image["path"]).stem.split("_")[1]) % 2 == 0 else 1
        client.put(f"/projects/{project['id']}/dataset/images/{image['id']}/labels", json={"labels": [label]})

    record = export(client, project, target="runpod", base_model=str(WEIGHTS), epochs=1, batch_size=4, img_size=64,
                    split_train=50, split_val=50)
    assert record["task"] == "classify" and record["classes"] == ["blue", "red"]
    assert record["training"]["model"] == "weights/yolov8n-cls.pt"

    # The "other machine": only the extracted package and an output folder.
    machine = tmp_path / "pod"
    with zipfile.ZipFile(record["archive"]) as package:
        package.extractall(machine / "package")
    trained = subprocess.run(
        [sys.executable, "-I", str(machine / "package" / "vf_train.py"), "--output-dir", str(machine / "out"),
         "--device", "cpu", "--workers", "0"],
        capture_output=True, text=True, cwd=machine,
    )
    assert trained.returncode == 0, trained.stdout[-3000:] + trained.stderr[-3000:]
    results = machine / "out" / f"visionforge_results_{record['package_id']}.zip"

    response = client.post(f"/projects/{project['id']}/remote-training/results", json={"archive_path": str(results)})
    assert response.status_code == 200, response.text
    run_id = response.json()["run_id"]
    job = orchestrator.queued_jobs.pop(run_id)
    orchestrator.queued_run_ids.discard(run_id)
    while not orchestrator.queue.empty():
        orchestrator.queue.get_nowait()
    await orchestrator._run_job(job)

    run = manifests.load_manifest(paths.get_run_dir(project["id"], run_id) / "run.json")
    assert run["status"] == "completed"
    assert "accuracy" in run["final_metrics"]
    variant = next(paths.get_variants_dir(project["id"]).glob("*/variant.json")).parent
    assert (variant / "model.pt").stat().st_size > 100_000

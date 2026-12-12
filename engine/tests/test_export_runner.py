"""The export runner must read inference history from SQLite, not the marker file.

Regression: `_collect_validation_assets` did `json.loads(history.json.read_text())`,
but that file is the empty marker `manifests._touch_marker` leaves on disk -- the
data lives in `json_documents`. Every export package shipped zero validation images.
"""

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

pytest.importorskip("ultralytics")


def test_inference_history_is_read_from_sqlite(isolated_workspace):
    from engine.io import manifests, paths
    from engine.runners.yolo_export import _load_inference_history

    history_path = paths.get_project_inference_history_path("abcd1234")
    manifests.save_manifest(history_path, {"items": [{"id": "h1"}, {"id": "h2"}]})
    assert history_path.read_text() == "", "precondition: the on-disk file is only a marker"

    assert [item["id"] for item in _load_inference_history(history_path)["items"]] == ["h1", "h2"]


def test_missing_history_yields_no_items(isolated_workspace):
    from engine.io import paths
    from engine.runners.yolo_export import _load_inference_history

    assert _load_inference_history(paths.get_project_inference_history_path("none0000")) == {"items": []}


def test_deployment_model_details_use_the_variant_and_recorded_training_args(isolated_workspace):
    from engine.io import manifests, paths
    from engine.services.deployment_metadata import load_deployment_model

    variant_dir = paths.get_variant_dir("proj_demo", "var_demo")
    manifests.save_manifest(variant_dir / "variant.json", {
        "name": "Goalkeepers",
        "run_id": "run_demo",
        "base_model": "/private/models/yolo26n.pt",
        "hyperparameters": {"batch_size": 32, "split_train": 0.8, "runtime_config": {"secret": "private"}},
        "metrics": {"map50": 0.8737},
    })
    run_dir = paths.get_run_dir("proj_demo", "run_demo") / "yolo_run"
    run_dir.mkdir(parents=True)
    (run_dir / "args.yaml").write_text("batch: 16\nimgsz: 640\nlr0: 0.01\ndata: /private/dataset.yaml\n")

    details = load_deployment_model(variant_dir)
    assert details["base_model"] == "yolo26n.pt"
    assert {row["label"]: row["value"] for row in details["training"]} == {
        "Batch size": 16, "Training image size": 640, "Initial learning rate": 0.01, "Training split": "80%",
    }
    assert details["metrics"] == [{"label": "mAP50", "value": "0.8737"}]
    assert "private" not in str(details)


def test_export_packages_the_demo_and_training_metadata(isolated_workspace, monkeypatch):
    from engine.io import manifests, paths
    from engine.runners import yolo_export

    variant_dir = paths.get_variant_dir("proj_demo", "var_demo")
    variant_dir.mkdir(parents=True)
    (variant_dir / "model.pt").write_bytes(b"weights")
    manifests.save_manifest(variant_dir / "variant.json", {
        "name": "Goalkeepers", "hyperparameters": {"epochs": 50, "batch_size": 16},
    })

    class Model:
        task = "detect"
        names = {0: "Goalkeeper"}

        def __init__(self, weights):
            self.weights = Path(weights)

        def export(self, **kwargs):
            exported = self.weights.with_suffix(".onnx")
            exported.write_bytes(b"exported model")
            return exported

    package = variant_dir / "deploy" / "desktop_linux" / "pkg_demo"
    monkeypatch.setattr(yolo_export, "YOLO", Model)
    monkeypatch.setattr(sys, "argv", [
        "yolo_export.py", "--variant-path", str(variant_dir), "--variant-id", "var_demo",
        "--project-id", "proj_demo", "--target-id", "desktop_linux",
        "--output-dir", str(package / "artifacts"), "--package-dir", str(package),
    ])
    yolo_export.main()

    with ZipFile(package.with_suffix(".zip")) as archive:
        metadata = json.loads(archive.read("model.json"))
        assert metadata["name"] == "Goalkeepers"
        assert metadata["task"] == "detect"
        assert metadata["classes"] == {"0": "Goalkeeper"}
        assert metadata["training"] == [{"label": "Epochs", "value": 50}, {"label": "Batch size", "value": 16}]
        assert b"run_demo" in archive.read("demo_app.py")
        assert b"create_inference_app" in archive.read("inference_server.py")
        assert b"class RulesStore" in archive.read("deployment_rules.py")
        assert b"class ClipExports" in archive.read("deployment_clips.py")
        assert archive.read("deployment_fonts/DejaVuSans.ttf").startswith(b"\x00\x01\x00\x00")
        assert "deployment_fonts/LICENSE.txt" in archive.namelist()
        assert b'min_box_area' in archive.read("deployment_demo.py")
        assert b'id="timeline-template"' in archive.read("deployment_demo.html")

"""Variants, deployments and inference history (previously ~15-20% covered).

The fast tests seed variant/deployment manifests directly, the way the
post-processor and export runner write them. The `slow` test runs a real model.
"""

import io
import shutil
from pathlib import Path

import pytest

from engine.io import manifests, paths

CLS_WEIGHTS = Path(__file__).resolve().parents[1] / "runners" / "yolov8n-cls.pt"


def _make_variant(project_id, variant_id, created_at, run_id="run_aaaa1111", deployments=()):
    variant_dir = paths.get_variant_dir(project_id, variant_id)
    variant_dir.mkdir(parents=True, exist_ok=True)
    manifests.save_manifest(variant_dir / "variant.json", {
        "id": variant_id,
        "project_id": project_id,
        "run_id": run_id,
        "created_at": created_at,
        "metrics": {"accuracy": 0.9},
    })
    for deployment_id, target in deployments:
        package_dir = variant_dir / "deploy" / target / deployment_id
        package_dir.mkdir(parents=True)
        (package_dir / "model.onnx").write_bytes(b"onnx")
        manifests.save_manifest(package_dir / "manifest.json", {
            "id": deployment_id,
            "target_id": target,
            "created_at": created_at,
            "package_dir": str(package_dir),
        })
    return variant_dir


def _jpeg_bytes(color=(200, 20, 20)):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buffer, format="JPEG")
    return buffer.getvalue()


# --- variants -----------------------------------------------------------------

def test_list_variants_newest_first_with_deployments(client, project):
    _make_variant(project["id"], "var_old", "2026-01-01T00:00:00")
    _make_variant(project["id"], "var_new", "2026-02-01T00:00:00", deployments=[("deploy_1", "edge_generic")])

    variants = client.get(f"/projects/{project['id']}/variants").json()

    assert [v["id"] for v in variants] == ["var_new", "var_old"]
    assert [d["id"] for d in variants[0]["deployments"]] == ["deploy_1"]
    assert variants[1]["deployments"] == []
    assert variants[0]["validation"]["tested_images"] == 0


def test_delete_deployment_removes_files_and_its_manifest_row(client, project):
    variant_dir = _make_variant(
        project["id"], "var_1", "2026-01-01T00:00:00", deployments=[("deploy_1", "edge_generic")]
    )
    package_dir = variant_dir / "deploy" / "edge_generic" / "deploy_1"

    response = client.delete(f"/projects/{project['id']}/variants/var_1/deployments/deploy_1")

    assert response.status_code == 200, response.text
    assert not package_dir.exists()
    # Regression: the SQLite row outlived the directory.
    package_dir.mkdir(parents=True)
    assert manifests.manifest_exists(package_dir / "manifest.json") is False


def test_delete_unknown_deployment_is_404(client, project):
    _make_variant(project["id"], "var_1", "2026-01-01T00:00:00", deployments=[("deploy_1", "edge_generic")])
    response = client.delete(f"/projects/{project['id']}/variants/var_1/deployments/nope")
    assert response.status_code == 404


def test_deleting_a_run_removes_its_variants_and_their_rows(client, project):
    run = client.post(f"/projects/{project['id']}/runs", json={"config": {"epochs": 1}}).json()
    from engine.orchestrator import orchestrator

    # Not actually started; take it off the queue so delete does not answer 409.
    orchestrator.queued_run_ids.discard(run["run_id"])
    orchestrator.queued_jobs.pop(run["run_id"], None)
    while not orchestrator.queue.empty():
        orchestrator.queue.get_nowait()
    variant_dir = _make_variant(project["id"], "var_x", "2026-01-01T00:00:00", run_id=run["run_id"])

    response = client.delete(f"/projects/{project['id']}/runs/{run['run_id']}")

    assert response.status_code == 200, response.text
    assert response.json()["variants_deleted"] == ["var_x"]
    variant_dir.mkdir(parents=True)
    assert manifests.manifest_exists(variant_dir / "variant.json") is False


def test_manifest_sweep_does_not_touch_lookalike_siblings(isolated_workspace):
    """Regression: LIKE treated `_` as a wildcard, so sweeping `run_ab` also
    deleted documents under `runXab`."""
    runs = paths.get_runs_dir("abcd1234")
    manifests.save_manifest(runs / "run_ab" / "run.json", {"id": "run_ab"})
    manifests.save_manifest(runs / "runXab" / "run.json", {"id": "runXab"})
    manifests.save_manifest(runs / "RUN_AB" / "run.json", {"id": "RUN_AB"})

    manifests.delete_manifests_under(runs / "run_ab")

    assert manifests.load_manifest(runs / "runXab" / "run.json")["id"] == "runXab"
    assert manifests.load_manifest(runs / "RUN_AB" / "run.json")["id"] == "RUN_AB"
    shutil.rmtree(runs / "run_ab")
    assert manifests.manifest_exists(runs / "run_ab" / "run.json") is False


# --- inference history ----------------------------------------------------------

def _record(project_id, variant_id, image_bytes, class_name):
    from engine.services.inference_history import inference_history_service

    return inference_history_service.record_inference(project_id, variant_id, "photo.jpg", image_bytes, {
        "task": "classify",
        "predictions": [{"class_id": 0, "class_name": class_name, "confidence": 0.9}],
        "latency_ms": 5.0,
    })


def test_history_records_and_dedupes_by_image_content(client, project):
    image = _jpeg_bytes()
    first = _record(project["id"], "var_a", image, "cat")
    again = _record(project["id"], "var_b", image, "cat")

    assert first["image_id"] == again["image_id"]
    items = client.get(f"/projects/{project['id']}/inference/history").json()
    items = items["items"] if isinstance(items, dict) else items
    assert len(items) == 1
    assert set(items[0]["variants"]) == {"var_a", "var_b"}

    image_response = client.get(f"/projects/{project['id']}/inference/history/images/{first['image_id']}")
    assert image_response.status_code == 200
    assert image_response.content == image


def test_manual_feedback_drives_auto_feedback_for_other_variants(client, project):
    image = _jpeg_bytes()
    entry = _record(project["id"], "var_a", image, "cat")

    response = client.post(
        f"/projects/{project['id']}/inference/history/{entry['image_id']}/feedback",
        data={"variant_id": "var_a", "verdict": "correct"},
    )
    assert response.status_code == 200, response.text

    # A second variant predicting the same class is auto-marked correct...
    agreeing = _record(project["id"], "var_b", image, "cat")
    assert agreeing["variants"]["var_b"]["feedback"] == "correct"
    assert agreeing["variants"]["var_b"]["feedback_origin"] == "auto"
    # ...and one predicting a different class is auto-marked incorrect.
    disagreeing = _record(project["id"], "var_c", image, "dog")
    assert disagreeing["variants"]["var_c"]["feedback"] == "incorrect"


def test_detection_feedback_follows_geometry_and_preserves_other_boxes(client, project):
    from engine.services.inference_history import inference_history_service

    project_id = project["id"]
    image = _jpeg_bytes()
    field = [2, 4, 12, 24]
    sideline = [35, 30, 45, 50]
    close = [36, 30, 46, 50]

    def record(variant_id, *boxes, label="goalkeeper"):
        return inference_history_service.record_inference(project_id, variant_id, "pitch.jpg", image, {
            "task": "detect",
            "predictions": [{"class_id": 0, "class_name": label, "confidence": .8, "box": box} for box in boxes],
        })

    entry = record("source", field, sideline)
    url = f"/projects/{project_id}/inference/history/{entry['image_id']}/feedback/box"
    tested_at = entry["variants"]["source"]["tested_at"]
    record("field", field)
    record("overlap", close)
    record("other_class", close, label="referee")

    def review(index, verdict):
        response = client.post(url, json={"variant_id": "source", "prediction_index": index,
                                          "verdict": verdict, "tested_at": tested_at})
        assert response.status_code == 200, response.text
        return response.json()["variants"]

    correct = review(0, "correct")
    assert correct["source"]["feedback"] is None  # One of two boxes has been reviewed.
    assert correct["field"]["feedback"] == "correct"
    assert correct["overlap"]["feedback"] is None

    wrong = review(1, "wrong_position")
    assert wrong["source"]["box_feedback"] == {"0": "correct", "1": "wrong_position"}
    assert wrong["source"]["feedback"] == wrong["overlap"]["feedback"] == "incorrect"
    assert wrong["overlap"]["box_feedback"] == {"0": "wrong_position"}
    assert wrong["field"]["feedback"] == "correct"
    assert wrong["other_class"]["feedback"] is None

    rerun = record("overlap", field, close)["variants"]["overlap"]
    assert rerun["box_feedback"] == {"0": "correct", "1": "wrong_position"}
    assert record("unrelated", [50, 50, 60, 60])["variants"]["unrelated"]["feedback"] is None
    assert record("new", close)["variants"]["new"]["feedback"] == "incorrect"

    cleared = review(1, None)
    assert cleared["source"]["box_feedback"] == {"0": "correct"}
    assert cleared["source"]["feedback"] is None
    assert cleared["new"]["feedback"] is None
    assert cleared["field"]["feedback"] == "correct"

    record("source", sideline, field)
    stale = client.post(url, json={"variant_id": "source", "prediction_index": 1,
                                    "verdict": "wrong_position", "tested_at": tested_at})
    assert stale.status_code == 400


def test_feedback_for_unknown_image_is_400(client, project):
    response = client.post(
        f"/projects/{project['id']}/inference/history/deadbeef/feedback",
        data={"variant_id": "var_a", "verdict": "correct"},
    )
    assert response.status_code == 400


def test_history_survives_a_missing_marker_file(project):
    """Regression: `_load_history` gated on the marker file; when it was missing the
    history looked empty and the next record saved over the real one."""
    from engine.services.inference_history import inference_history_service

    _record(project["id"], "var_a", _jpeg_bytes((10, 200, 10)), "cat")
    marker = paths.get_project_inference_history_path(project["id"])
    marker.unlink()

    _record(project["id"], "var_a", _jpeg_bytes((10, 10, 200)), "dog")

    assert len(inference_history_service.list_history(project["id"])) == 2


def test_infer_on_unknown_variant_is_404(client, project):
    response = client.post(
        "/variants/nope/infer",
        data={"project_id": project["id"]},
        files={"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 404


def test_infer_without_weights_is_400(client, project):
    _make_variant(project["id"], "var_noweights", "2026-01-01T00:00:00")
    response = client.post(
        "/variants/var_noweights/infer",
        data={"project_id": project["id"]},
        files={"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 400


@pytest.mark.slow
def test_real_inference_returns_predictions_and_records_history(client, project):
    pytest.importorskip("ultralytics")
    if not CLS_WEIGHTS.exists():
        pytest.skip("bundled yolov8n-cls.pt weights not present")
    variant_dir = _make_variant(project["id"], "var_real", "2026-01-01T00:00:00")
    shutil.copy(CLS_WEIGHTS, variant_dir / "model.pt")

    response = client.post(
        "/variants/var_real/infer",
        data={"project_id": project["id"]},
        files={"file": ("a.jpg", _jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"] == "classify"
    assert body["predictions"], "top-k predictions expected"
    assert 0.0 <= body["predictions"][0]["confidence"] <= 1.0
    assert body["history_item"]["variants"]["var_real"]["predictions"] == body["predictions"]

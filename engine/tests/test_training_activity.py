from types import SimpleNamespace

from engine.services.training_activity import latest_metric
from engine.services.training_devices import training_execution_metrics


def test_activity_ignores_partial_records_and_preserves_actual_zero(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"epoch":3,"map50":0,"execution":{"backend":"mps","device":"mps","mps_memory":{"tensor_bytes":128}}}\n{"epoch":')
    assert latest_metric(metrics) == {
        "epoch": 3, "map50": 0,
        "execution": {"backend": "mps", "device": "mps", "mps_memory": {"tensor_bytes": 128}},
    }


def test_mps_memory_is_observed_in_worker_and_kept_separate():
    torch = SimpleNamespace(mps=SimpleNamespace(current_allocated_memory=lambda: 8, driver_allocated_memory=lambda: 16))
    assert training_execution_metrics(torch, "mps") == {
        "backend": "mps", "device": "mps", "mps_memory": {"tensor_bytes": 8, "driver_bytes": 16},
    }
    assert training_execution_metrics(torch, "cpu") == {"backend": "cpu", "device": "cpu"}


def test_activity_is_available_on_idle_engine(client):
    response = client.get("/training/activity")
    assert response.status_code == 200
    assert response.json() == {"active": [], "pending": [], "processing": 0}
    assert client.get("/training/queue").json() == {"active": None, "pending": []}

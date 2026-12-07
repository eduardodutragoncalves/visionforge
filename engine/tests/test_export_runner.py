"""The export runner must read inference history from SQLite, not the marker file.

Regression: `_collect_validation_assets` did `json.loads(history.json.read_text())`,
but that file is the empty marker `manifests._touch_marker` leaves on disk -- the
data lives in `json_documents`. Every export package shipped zero validation images.
"""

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

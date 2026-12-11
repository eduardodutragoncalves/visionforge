"""Characterization tests for the dataset API.

This is the layer Fase 3 replaces (single JSON blob -> relational tables), so these
tests are the contract that migration must not break. They exercise the API surface
rather than the service internals precisely so the storage swap stays invisible.
"""

import pytest


@pytest.fixture
def dataset_project(client, project, sample_images):
    """A project with three ingested images."""
    response = client.post(
        f"/projects/{project['id']}/dataset/ingest/files",
        json={"paths": sample_images},
    )
    assert response.status_code == 200, response.text
    return project


def _images(client, project_id, **params):
    response = client.get(f"/projects/{project_id}/dataset/images", params=params)
    assert response.status_code == 200, response.text
    return response.json()


# --- shape of a fresh dataset ----------------------------------------------

def test_get_dataset_creates_default_manifest(client, project):
    dataset = client.get(f"/projects/{project['id']}/dataset").json()

    assert dataset["project_id"] == project["id"]
    assert dataset["id"] == f"dataset_{project['id']}"
    assert dataset["task"] == "classification"
    assert dataset["format"] == "yolo"
    assert dataset["images"] == []
    assert dataset["classes"] == []
    assert dataset["sources"] == []


def test_dataset_task_follows_project_analysis_type(client):
    project = client.post("/projects", json={"name": "Det", "analysis_type": "detection"}).json()
    dataset = client.get(f"/projects/{project['id']}/dataset").json()
    assert dataset["task"] == "detection"


def test_update_dataset_config_changes_task(client, project):
    updated = client.put(
        f"/projects/{project['id']}/dataset",
        json={"task": "detection"},
    ).json()
    assert updated["task"] == "detection"


def test_trained_detection_model_can_preannotate_its_project(client, sample_images, monkeypatch):
    from engine.io import manifests, paths
    from engine.services.inference_service import inference_service

    project_id = client.post("/projects", json={"name": "Pitch", "analysis_type": "detection"}).json()["id"]
    other_id = client.post("/projects", json={"name": "Other", "analysis_type": "detection"}).json()["id"]
    dataset = f"/projects/{project_id}/dataset"
    assert client.post(f"{dataset}/ingest/files", json={"paths": sample_images[:1]}).status_code == 200
    assert client.put(f"{dataset}/classes", json={"classes": [{"id": 42, "name": "goalkeeper"}]}).status_code == 200
    image_id = _images(client, project_id)[0]["id"]

    def save_variant(owner, variant_id, task):
        variant = paths.get_variant_dir(owner, variant_id)
        variant.mkdir(parents=True)
        (variant / "model.pt").touch()
        manifests.save_manifest(variant / "variant.json", {
            "id": variant_id, "project_id": owner, "name": variant_id,
            "run_id": f"run_{variant_id}", "hyperparameters": {"task": task},
        })
        run = paths.get_run_dir(owner, f"run_{variant_id}")
        run.mkdir(parents=True)
        (run / "data.yaml").write_text("names: [goalkeeper, ball]\n", encoding="utf-8")
        return variant

    selected_variant = save_variant(project_id, "trained", "detection")
    save_variant(project_id, "classifier", "classification")
    save_variant(other_id, "foreign", "detection")

    api = f"{dataset}/autolabel/detection"
    response = client.get(f"{api}/models")
    assert response.status_code == 200, response.text
    assert {model["engine"] for model in response.json()["models"]} == {"project", "yolo", "football"}
    [model] = [model for model in response.json()["models"] if model["engine"] == "project"]
    assert model["id"] == "trained"
    assert model["classes"] == ["goalkeeper", "ball"]
    assert model["downloaded"]

    def run_inference(variant, image_bytes, **thresholds):
        assert variant == selected_variant
        assert image_bytes
        assert thresholds["conf_threshold"] == 0.7
        return {"task": "detect", "image_size": (100, 200), "predictions": [
            {"class_id": 0, "class_name": "goalkeeper", "confidence": .9, "box": [10, 20, 50, 100]},
            {"class_id": 1, "class_name": "ball", "confidence": .9, "box": [55, 100, 65, 150]},
        ]}

    monkeypatch.setattr(inference_service, "run_inference", run_inference)
    request = {"engine": "project", "model_size": "trained", "image_ids": [image_id], "class_names": ["goalkeeper"]}
    assert client.post(f"{api}/run", json={**request, "model_size": "foreign"}).status_code == 400
    response = client.post(f"{api}/run", json=request)
    assert response.status_code == 200, response.text
    assert response.json()["model_size"] == "trained"
    assert response.json()["boxes"] == 1
    response = client.get(f"{api}/suggestions", params={"engine": "project", "model_size": "trained"})
    [suggestion] = response.json()["suggestions"][image_id]["boxes"]
    assert suggestion["dataset_class_id"] == 42
    assert not _images(client, project_id)[0]["boxes"]
    assert client.get(f"{api}/suggestions").json()["count"] == 0
    assert client.post(f"{api}/apply", json=request).status_code == 200
    assert _images(client, project_id)[0]["boxes"] == [{"class_id": 42, "x": .1, "y": .1, "w": .4, "h": .4}]

    manual_box = {"class_id": 42, "x": .7, "y": .7, "w": .1, "h": .2}
    image_url = f"{dataset}/images/{image_id}"
    assert client.put(f"{image_url}/boxes", json={"boxes": [manual_box]}).status_code == 200
    assert client.put(f"{image_url}/status", json={"detection_done": True}).status_code == 200
    assert client.post(f"{api}/run", json=request).json()["processed"] == 0
    response = client.post(f"{api}/run", json={**request, "only_unlabeled": False})
    assert response.status_code == 200, response.text
    assert (response.json()["processed"], response.json()["boxes"]) == (1, 1)
    assert _images(client, project_id)[0]["boxes"] == [manual_box]
    reviewer = {"engine": "project", "model_size": "trained", "class_names": ["goalkeeper"]}
    response = client.get(f"{api}/suggestions", params={**reviewer, "only_unlabeled": False})
    assert response.json()["suggestions"][image_id]["status"] == "pending"
    reviewed = client.put(f"{image_url}/review", json=reviewer)
    assert reviewed.status_code == 200, reviewed.text
    assert reviewed.json()["image"]["boxes"] == [manual_box, {"class_id": 42, "x": .1, "y": .1, "w": .4, "h": .4}]

    response = client.post(f"{dataset}/classes/use-model", json={
        "engine": "project", "model_size": "trained", "expected_classes": [{"id": 42, "name": "goalkeeper"}],
    })
    assert response.status_code == 200, response.text
    assert [entry["name"] for entry in response.json()["classes"]] == ["goalkeeper", "ball"]


# --- ingestion --------------------------------------------------------------

def test_ingest_files_copies_images_into_workspace(client, project, sample_images, isolated_workspace):
    client.post(f"/projects/{project['id']}/dataset/ingest/files", json={"paths": sample_images})

    dataset = client.get(f"/projects/{project['id']}/dataset").json()
    assert len(dataset["images"]) == 3

    images_dir = isolated_workspace / "projects" / project["id"] / "dataset" / "images"
    assert len(list(images_dir.glob("*.jpg"))) == 3
    # Ingested images live under the project workspace, not at their source path.
    for image in dataset["images"]:
        assert str(images_dir) in image["path"]


def test_ingested_images_start_unlabeled(dataset_project, client):
    for image in _images(client, dataset_project["id"]):
        assert image["labels"] == []
        assert image["boxes"] == []
        assert image["split"] == "unassigned"
        assert image["detection_done"] is False
        assert image["is_augmented"] is False


def test_ingesting_same_files_twice_does_not_duplicate_entries(client, project, sample_images):
    client.post(f"/projects/{project['id']}/dataset/ingest/files", json={"paths": sample_images})
    client.post(f"/projects/{project['id']}/dataset/ingest/files", json={"paths": sample_images})

    dataset = client.get(f"/projects/{project['id']}/dataset").json()
    ids = [image["id"] for image in dataset["images"]]
    assert len(ids) == len(set(ids)), "image ids must stay unique"


def test_ingest_records_a_source(dataset_project, client):
    dataset = client.get(f"/projects/{dataset_project['id']}/dataset").json()
    assert len(dataset["sources"]) == 1
    assert dataset["sources"][0]["type"] == "file"


# --- pagination -------------------------------------------------------------

def test_list_images_respects_limit(dataset_project, client):
    assert len(_images(client, dataset_project["id"], limit=2)) == 2


def test_list_images_respects_offset(dataset_project, client):
    everything = _images(client, dataset_project["id"])
    assert _images(client, dataset_project["id"], offset=1) == everything[1:]


def test_list_images_offset_past_end_is_empty(dataset_project, client):
    assert _images(client, dataset_project["id"], offset=99) == []


# --- classes ----------------------------------------------------------------

def test_update_classes_assigns_ids_and_colors(client, project):
    updated = client.put(
        f"/projects/{project['id']}/dataset/classes",
        json={"classes": [{"name": "cat"}, {"name": "dog"}]},
    ).json()

    classes = updated["classes"]
    assert [cls["name"] for cls in classes] == ["cat", "dog"]
    assert [cls["id"] for cls in classes] == [0, 1]
    assert all(cls["color"].startswith("#") for cls in classes)


# --- labels -----------------------------------------------------------------

def test_update_image_labels_persists(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]

    response = client.put(
        f"/projects/{project_id}/dataset/images/{image_id}/labels",
        json={"labels": [1]},
    )
    assert response.status_code == 200
    assert response.json()["labels"] == [1]

    reloaded = next(img for img in _images(client, project_id) if img["id"] == image_id)
    assert reloaded["labels"] == [1]


def test_update_image_labels_deduplicates_and_sorts(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]

    body = client.put(
        f"/projects/{project_id}/dataset/images/{image_id}/labels",
        json={"labels": [3, 1, 3, 1, 2]},
    ).json()
    assert body["labels"] == [1, 2, 3]


def test_update_labels_for_unknown_image_is_rejected(dataset_project, client):
    response = client.put(
        f"/projects/{dataset_project['id']}/dataset/images/nope/labels",
        json={"labels": [0]},
    )
    assert response.status_code == 400


def test_batch_label_update_reports_count(dataset_project, client):
    project_id = dataset_project["id"]
    ids = [image["id"] for image in _images(client, project_id)[:2]]

    body = client.put(
        f"/projects/{project_id}/dataset/images/labels",
        json={"image_ids": ids, "labels": [2]},
    ).json()
    assert body == {"updated": 2}

    labeled = {img["id"]: img["labels"] for img in _images(client, project_id)}
    assert all(labeled[image_id] == [2] for image_id in ids)


def test_batch_label_update_ignores_unknown_ids(dataset_project, client):
    body = client.put(
        f"/projects/{dataset_project['id']}/dataset/images/labels",
        json={"image_ids": ["ghost"], "labels": [0]},
    ).json()
    assert body == {"updated": 0}


# --- boxes ------------------------------------------------------------------

def test_update_boxes_persists_and_clamps_to_unit_range(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]

    body = client.put(
        f"/projects/{project_id}/dataset/images/{image_id}/boxes",
        json={"boxes": [
            {"class_id": 0, "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
            {"class_id": 1, "x": -0.5, "y": 1.5, "w": 2.0, "h": 0.5},
        ]},
    ).json()

    assert body["boxes"][0] == {"class_id": 0, "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}
    # Out-of-range coordinates are clamped into [0, 1] rather than rejected.
    assert body["boxes"][1] == {"class_id": 1, "x": 0.0, "y": 1.0, "w": 1.0, "h": 0.5}


def test_update_boxes_replaces_previous_boxes(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]
    url = f"/projects/{project_id}/dataset/images/{image_id}/boxes"

    client.put(url, json={"boxes": [{"class_id": 0, "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}]})
    body = client.put(url, json={"boxes": [{"class_id": 5, "x": 0.9, "y": 0.9, "w": 0.05, "h": 0.05}]}).json()

    assert len(body["boxes"]) == 1
    assert body["boxes"][0]["class_id"] == 5


def test_update_image_status_sets_detection_done(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]

    body = client.put(
        f"/projects/{project_id}/dataset/images/{image_id}/status",
        json={"detection_done": True},
    ).json()
    assert body["detection_done"] is True


def test_update_image_status_without_field_is_400(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]

    response = client.put(
        f"/projects/{project_id}/dataset/images/{image_id}/status",
        json={},
    )
    assert response.status_code == 400


# --- deletion ---------------------------------------------------------------

def test_delete_image_removes_it_from_the_dataset(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]

    assert client.delete(f"/projects/{project_id}/dataset/images/{image_id}").status_code == 200

    remaining = [image["id"] for image in _images(client, project_id)]
    assert image_id not in remaining
    assert len(remaining) == 2


def test_batch_delete_images(dataset_project, client):
    project_id = dataset_project["id"]
    ids = [image["id"] for image in _images(client, project_id)[:2]]

    response = client.post(f"/projects/{project_id}/dataset/images/delete", json={"image_ids": ids})
    assert response.status_code == 200
    assert len(_images(client, project_id)) == 1


# --- served files -----------------------------------------------------------

def test_image_file_endpoint_serves_bytes(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]

    response = client.get(f"/projects/{project_id}/dataset/images/{image_id}/file")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert len(response.content) > 0


def test_thumbnail_endpoint_returns_cacheable_jpeg(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]

    response = client.get(f"/projects/{project_id}/dataset/images/{image_id}/thumbnail", params={"size": 64})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert "max-age" in response.headers["cache-control"]


def test_thumbnail_for_unknown_image_is_404(dataset_project, client):
    response = client.get(f"/projects/{dataset_project['id']}/dataset/images/ghost/thumbnail")
    assert response.status_code == 404


# --- project stats reflect dataset edits -----------------------------------

def test_project_stats_count_labeled_images(dataset_project, client):
    project_id = dataset_project["id"]
    image_id = _images(client, project_id)[0]["id"]
    client.put(f"/projects/{project_id}/dataset/images/{image_id}/labels", json={"labels": [0]})

    stats = client.get(f"/projects/{project_id}").json()
    assert stats["images_total"] == 3
    assert stats["labeled_images"] == 1
    assert stats["labels_total"] == 1

"""Training-compatibility report and label replacement for imported datasets."""

import pytest

from engine.db.repositories.dataset_repository import dataset_repository
from engine.services.dataset_compatibility import check_compatibility, trainable_models
from engine.services.dataset_service import DatasetService


def _box(class_id, w=0.2, h=0.2):
    return {"class_id": class_id, "x": 0.1, "y": 0.1, "w": w, "h": h}


def _image(tmp_path, name, *, labels=(), boxes=(), done=False, split="unassigned", on_disk=True):
    path = tmp_path / f"{name}.jpg"
    if on_disk:
        path.write_bytes(b"jpeg")
    return {
        "id": name, "path": str(path), "split": split, "labels": list(labels), "boxes": list(boxes),
        "detection_done": done, "is_augmented": False, "augmentation_source_id": None,
    }


def _dataset(task, classes, images):
    return {"task": task, "classes": classes, "images": images}


def _codes(report, level):
    return [issue["code"] for issue in report["issues"] if issue["level"] == level]


def test_models_offered_per_task():
    assert [model["id"] for model in trainable_models("detection")][:2] == ["yolo26n.pt", "yolo26s.pt"]
    assert trainable_models("classification")[-1]["id"] == "yolov8x-cls.pt"
    assert trainable_models("segmentation") == []


def test_a_labeled_detection_dataset_is_compatible_with_every_detection_model(tmp_path):
    report = check_compatibility(_dataset("detection", [{"id": 0, "name": "player"}, {"id": 1, "name": "ball"}], [
        _image(tmp_path, "a", boxes=[_box(0), _box(1)], done=True, split="train"),
        _image(tmp_path, "b", boxes=[_box(0)], done=True, split="val"),
    ]))

    assert report["compatible"] is True
    assert report["issues"] == []
    assert len(report["models"]) == 15
    assert report["summary"] == {"images": 2, "trainable_images": 2, "annotations": 3, "classes": 2}
    assert report["classes"][0] == {"id": 0, "name": "player", "color": None, "images": 2, "annotations": 2}


def test_detection_reports_what_the_trainer_would_drop(tmp_path):
    report = check_compatibility(_dataset("detection", [{"id": 0, "name": "player"}, {"id": 1, "name": "ghost"}], [
        _image(tmp_path, "a", boxes=[_box(0), _box(7), _box(0, w=0)], done=True, split="train"),
        _image(tmp_path, "b", boxes=[_box(0)]),
        _image(tmp_path, "gone", boxes=[_box(0)], done=True, on_disk=False),
    ]))

    assert report["compatible"] is True
    assert set(_codes(report, "warning")) == {
        "degenerate_boxes", "unknown_class", "unreviewed_images", "no_validation_split", "missing_files",
        "empty_classes", "too_few_images",
    }
    assert report["summary"]["annotations"] == 1


@pytest.mark.parametrize("dataset, error", [
    (_dataset("detection", [{"id": 0, "name": "player"}], []), "no_images"),
    (_dataset("detection", [], []), "no_classes"),
    (_dataset("segmentation", [{"id": 0, "name": "player"}], []), "unsupported_task"),
])
def test_blocking_problems_make_the_dataset_incompatible(dataset, error):
    report = check_compatibility(dataset)
    assert report["compatible"] is False
    assert report["models"] == []
    assert error in _codes(report, "error")


def test_classification_needs_two_labeled_classes_and_uses_the_first_label(tmp_path):
    classes = [{"id": 0, "name": "cat"}, {"id": 1, "name": "dog"}]
    one_class = check_compatibility(_dataset("classification", classes, [
        _image(tmp_path, "a", labels=[0]), _image(tmp_path, "b", labels=[0]),
    ]))
    assert "single_class" in _codes(one_class, "error")

    report = check_compatibility(_dataset("classification", classes, [
        _image(tmp_path, "a", labels=[0, 1]), _image(tmp_path, "b", labels=[0]),
        _image(tmp_path, "c", labels=[1]), _image(tmp_path, "d"),
    ]))
    assert report["compatible"] is True
    assert set(_codes(report, "warning")) == {"multiple_labels", "small_classes"}
    assert [entry["images"] for entry in report["classes"]] == [2, 1]


# --- replacing labels after import -----------------------------------------


def _seed(tmp_path):
    dataset = {
        "id": "dataset_p", "project_id": "p", "root_path": "", "task": "detection", "format": "yolo",
        "created_at": "t", "updated_at": "t", "sources": [],
        "classes": [{"id": 0, "name": "player1", "color": "#111111"}, {"id": 1, "name": "ball"},
                    {"id": 2, "name": "player", "color": "#222222"}],
        "images": [
            _image(tmp_path, "a", boxes=[_box(0), _box(1)], done=True),
            _image(tmp_path, "b", boxes=[_box(2)], done=True),
            _image(tmp_path, "c", labels=[0, 2]),
        ],
    }
    dataset_repository.replace("p", dataset)
    return DatasetService()


def _expected(service):
    return [{"id": entry["id"], "name": entry["name"]} for entry in service.get_dataset("p")["classes"]]


def test_renaming_to_a_free_name_keeps_ids_so_annotations_follow(isolated_workspace, tmp_path):
    service = _seed(tmp_path)

    result = service.rename_class("p", 1, "  football ", _expected(service))

    assert result == {"class": {"id": 1, "name": "football"}, "merged": False, "updated_images": 1}
    dataset = service.get_dataset("p")
    assert [entry["name"] for entry in dataset["classes"]] == ["player1", "football", "player"]
    assert dataset["images"][0]["boxes"][1]["class_id"] == 1


def test_renaming_to_an_existing_name_merges_and_rewrites_every_annotation(isolated_workspace, tmp_path):
    service = _seed(tmp_path)

    result = service.rename_class("p", 0, "Player", _expected(service))

    assert result["merged"] is True
    assert result["updated_images"] == 2
    assert result["class"]["id"] == 2
    dataset = service.get_dataset("p")
    assert [(entry["id"], entry["name"]) for entry in dataset["classes"]] == [(1, "ball"), (2, "player")]
    assert dataset["classes"][1]["merged_from"] == [{"id": 0, "name": "player1"}]
    assert [box["class_id"] for box in dataset["images"][0]["boxes"]] == [2, 1]
    assert dataset["images"][2]["labels"] == [2]
    # The retired id is never reissued, and edits that still send it land on the target.
    assert dataset["next_class_id"] == 3
    assert service.update_image_labels("p", "c", [0])["labels"] == [2]

    report = check_compatibility(dataset)
    assert report["compatible"] is True
    assert {entry["name"]: entry["annotations"] for entry in report["classes"]} == {"ball": 1, "player": 2}


def test_rename_rejects_stale_class_lists_and_bad_names(isolated_workspace, tmp_path):
    service = _seed(tmp_path)
    expected = _expected(service)

    with pytest.raises(ValueError, match="1–120"):
        service.rename_class("p", 0, "   ", expected)
    with pytest.raises(ValueError, match="no longer exists"):
        service.rename_class("p", 99, "x", expected)
    with pytest.raises(ValueError, match="changed while you were editing"):
        service.rename_class("p", 0, "x", expected[:1])
    assert _expected(service) == expected


def test_compatibility_and_rename_endpoints(client, project, tmp_path):
    project_id = project["id"]
    dataset = DatasetService().get_dataset(project_id)
    dataset.update(task="detection", classes=[{"id": 0, "name": "player1"}, {"id": 1, "name": "player"}],
                   images=[_image(tmp_path, "a", boxes=[_box(0)], done=True)])
    dataset_repository.replace(project_id, dataset)

    report = client.get(f"/projects/{project_id}/dataset/compatibility").json()
    assert report["compatible"] is True
    assert "empty_classes" in [issue["code"] for issue in report["issues"]]

    expected = [{"id": entry["id"], "name": entry["name"]} for entry in report["classes"]]
    response = client.post(f"/projects/{project_id}/dataset/classes/0/rename",
                           json={"name": "player", "expected_classes": expected})
    assert response.status_code == 200, response.text
    assert response.json()["merged"] is True

    report = client.get(f"/projects/{project_id}/dataset/compatibility").json()
    assert report["issues"] == [{"level": "warning", "code": "too_few_images",
                                 "message": "Only one image can be used; training needs more."}]
    stale = client.post(f"/projects/{project_id}/dataset/classes/1/rename",
                        json={"name": "x", "expected_classes": expected})
    assert stale.status_code == 400

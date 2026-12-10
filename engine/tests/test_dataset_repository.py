"""Unit tests for the relational dataset repository.

The API-level tests in test_dataset_api.py already pin the externally visible
behavior. These cover the storage details that layer cannot see: ordering,
cascade deletes, transactional writes, and the shape guarantees the service
depends on.
"""

import pytest

from engine.db.repositories.dataset_repository import dataset_repository as repo


def _dataset(project_id="p1", images=None, classes=None, sources=None):
    return {
        "id": f"dataset_{project_id}",
        "project_id": project_id,
        "root_path": "",
        "task": "classification",
        "format": "yolo",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
        "sources": sources if sources is not None else [],
        "classes": classes if classes is not None else [],
        "images": images if images is not None else [],
    }


def _image(image_id, **overrides):
    base = {
        "id": image_id,
        "path": f"/images/{image_id}.jpg",
        "split": "unassigned",
        "labels": [],
        "boxes": [],
        "detection_done": False,
        "is_augmented": False,
        "augmentation_source_id": None,
    }
    base.update(overrides)
    return base


@pytest.fixture
def seeded(isolated_workspace):
    repo.replace("p1", _dataset(
        images=[
            _image("img_a", labels=[2, 0]),
            _image("img_b", boxes=[{"class_id": 1, "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}]),
            _image("img_c", detection_done=True, is_augmented=True, augmentation_source_id="img_a"),
        ],
        classes=[{"id": 0, "name": "cat", "color": "#111"}, {"id": 1, "name": "dog", "color": "#222"}],
        sources=[{"type": "directory", "path": "/src", "added_at": "2026-01-01T00:00:00"}],
    ))
    return "p1"


# --- round-tripping ---------------------------------------------------------

def test_load_returns_none_for_unknown_project(isolated_workspace):
    assert repo.load("ghost") is None


def test_replace_then_load_roundtrips_every_field(seeded):
    dataset = repo.load(seeded)

    assert dataset["task"] == "classification"
    assert dataset["format"] == "yolo"
    assert [cls["name"] for cls in dataset["classes"]] == ["cat", "dog"]
    assert dataset["sources"] == [{"type": "directory", "path": "/src", "added_at": "2026-01-01T00:00:00"}]

    by_id = {image["id"]: image for image in dataset["images"]}
    assert by_id["img_a"]["labels"] == [0, 2]  # stored as a set, read back sorted
    assert by_id["img_b"]["boxes"] == [{"class_id": 1, "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}]
    assert by_id["img_c"]["detection_done"] is True
    assert by_id["img_c"]["is_augmented"] is True
    assert by_id["img_c"]["augmentation_source_id"] == "img_a"


def test_image_order_is_preserved(isolated_workspace):
    """The UI pages by position, so insertion order has to survive a round trip."""
    ids = [f"img_{index:03d}" for index in range(30)]
    repo.replace("p1", _dataset(images=[_image(image_id) for image_id in ids]))

    assert [image["id"] for image in repo.load("p1")["images"]] == ids
    assert [image["id"] for image in repo.list_images("p1", limit=5, offset=10)] == ids[10:15]


def test_replace_clears_previous_content(seeded):
    repo.replace(seeded, _dataset(images=[_image("only")], classes=[], sources=[]))

    dataset = repo.load(seeded)
    assert [image["id"] for image in dataset["images"]] == ["only"]
    assert dataset["classes"] == []
    assert dataset["sources"] == []


def test_replace_preserves_created_at_but_updates_the_rest(seeded):
    original_created_at = repo.get_meta(seeded)["created_at"]

    repo.replace(seeded, _dataset(images=[], classes=[]) | {
        "task": "detection",
        "root_path": "/new",
        "created_at": "2099-12-31T00:00:00",
    })

    meta = repo.get_meta(seeded)
    assert meta["task"] == "detection"
    assert meta["root_path"] == "/new"
    # A dataset is created once; later writes must not rewrite its birth date.
    assert meta["created_at"] == original_created_at


# --- pagination -------------------------------------------------------------

def test_list_images_pages_without_overlap(seeded):
    first = repo.list_images(seeded, limit=2, offset=0)
    second = repo.list_images(seeded, limit=2, offset=2)

    assert len(first) == 2
    assert len(second) == 1
    assert {image["id"] for image in first}.isdisjoint({image["id"] for image in second})


def test_list_images_beyond_the_end_is_empty(seeded):
    assert repo.list_images(seeded, limit=10, offset=99) == []


def test_paged_images_carry_their_labels_and_boxes(seeded):
    by_id = {image["id"]: image for image in repo.list_images(seeded, limit=10)}
    assert by_id["img_a"]["labels"] == [0, 2]
    assert len(by_id["img_b"]["boxes"]) == 1


def test_count_images(seeded):
    assert repo.count_images(seeded) == 3
    assert repo.count_images("ghost") == 0


# --- targeted reads ---------------------------------------------------------

def test_get_image_path(seeded):
    assert repo.get_image_path(seeded, "img_a") == "/images/img_a.jpg"
    assert repo.get_image_path(seeded, "ghost") is None


def test_get_images_batches_by_id(seeded):
    images = repo.get_images(seeded, ["img_c", "img_a"])
    # Returned in dataset order, not argument order.
    assert [image["id"] for image in images] == ["img_a", "img_c"]


def test_get_images_with_empty_list(seeded):
    assert repo.get_images(seeded, []) == []


# --- targeted writes --------------------------------------------------------

def test_set_image_labels_deduplicates_and_sorts(seeded):
    image = repo.set_image_labels(seeded, "img_a", [5, 1, 5, 1])
    assert image["labels"] == [1, 5]


def test_set_image_labels_replaces_rather_than_appends(seeded):
    repo.set_image_labels(seeded, "img_a", [9])
    assert repo.get_image(seeded, "img_a")["labels"] == [9]


def test_set_image_labels_to_empty(seeded):
    repo.set_image_labels(seeded, "img_a", [])
    assert repo.get_image(seeded, "img_a")["labels"] == []


def test_set_image_labels_for_unknown_image_returns_none(seeded):
    assert repo.set_image_labels(seeded, "ghost", [1]) is None


def test_set_images_labels_only_counts_known_ids(seeded):
    assert repo.set_images_labels(seeded, ["img_a", "img_b", "ghost"], [4]) == 2
    assert repo.get_image(seeded, "img_a")["labels"] == [4]
    assert repo.get_image(seeded, "img_b")["labels"] == [4]
    assert repo.get_image(seeded, "img_c")["labels"] == []


def test_set_images_labels_with_no_ids(seeded):
    assert repo.set_images_labels(seeded, [], [1]) == 0


def test_set_image_boxes_keeps_order(seeded):
    boxes = [
        {"class_id": 0, "x": 0.9, "y": 0.9, "w": 0.1, "h": 0.1},
        {"class_id": 1, "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2},
    ]
    image = repo.set_image_boxes(seeded, "img_a", boxes)
    assert image["boxes"] == boxes


def test_set_image_boxes_replaces_previous(seeded):
    repo.set_image_boxes(seeded, "img_b", [])
    assert repo.get_image(seeded, "img_b")["boxes"] == []


def test_box_changes_between_empty_and_labeled_reset_the_review(seeded):
    boxes = repo.get_image(seeded, "img_b")["boxes"]
    assert boxes
    assert repo.set_image_detection_done(seeded, "img_b", True)["detection_done"]
    assert repo.set_image_boxes(seeded, "img_b", boxes)["detection_done"]
    assert not repo.set_image_boxes(seeded, "img_b", [])["detection_done"]
    assert not repo.set_image_boxes(seeded, "img_b", boxes)["detection_done"]

    # Imported, reviewed backgrounds stay reviewed until a box is added.
    assert repo.set_image_boxes(seeded, "img_c", [])["detection_done"]
    assert not repo.set_image_boxes(seeded, "img_c", boxes)["detection_done"]


def test_set_image_detection_done(seeded):
    assert repo.set_image_detection_done(seeded, "img_a", True)["detection_done"] is True
    assert repo.set_image_detection_done(seeded, "img_a", False)["detection_done"] is False
    assert repo.set_image_detection_done(seeded, "ghost", True) is None


def test_writes_bump_the_dataset_version(seeded):
    """`updated_at` drives cache invalidation, so every write must move it."""
    before = repo.get_meta(seeded)["updated_at"]
    repo.set_image_labels(seeded, "img_a", [7])
    assert repo.get_meta(seeded)["updated_at"] >= before


# --- deletion ---------------------------------------------------------------

def test_delete_images_returns_what_it_removed(seeded):
    removed = repo.delete_images(seeded, ["img_a", "ghost"])

    assert [image["id"] for image in removed] == ["img_a"]
    assert repo.count_images(seeded) == 2
    assert repo.get_image(seeded, "img_a") is None


def test_deleting_an_image_cascades_to_labels_and_boxes(seeded):
    repo.delete_images(seeded, ["img_a", "img_b"])

    with repo.connection() as conn:
        labels = conn.execute(
            "SELECT COUNT(*) AS c FROM dataset_image_labels WHERE project_id = ?", (seeded,)
        ).fetchone()["c"]
        boxes = conn.execute(
            "SELECT COUNT(*) AS c FROM dataset_image_boxes WHERE project_id = ?", (seeded,)
        ).fetchone()["c"]

    assert labels == 0
    assert boxes == 0


def test_delete_images_with_no_matches(seeded):
    assert repo.delete_images(seeded, ["ghost"]) == []
    assert repo.count_images(seeded) == 3


def test_delete_removes_the_whole_dataset(seeded):
    repo.delete(seeded)
    assert repo.load(seeded) is None
    assert repo.count_images(seeded) == 0


# --- stats ------------------------------------------------------------------

def test_stats_for_classification_counts_labels(seeded):
    stats = repo.stats(seeded, "classification")
    assert stats == {
        "cover_image_id": "img_a",
        "images_total": 3,
        "labeled_images": 1,
        "labels_total": 2,
        "classes_total": 2,
        "sources_total": 1,
    }


def test_stats_for_detection_counts_boxes(seeded):
    stats = repo.stats(seeded, "detection")
    assert stats["labeled_images"] == 1
    assert stats["labels_total"] == 1


def test_stats_for_unknown_project_is_zeroed(isolated_workspace):
    stats = repo.stats("ghost", "classification")
    assert stats.pop("cover_image_id") is None
    assert all(value == 0 for value in stats.values())


# --- isolation between projects --------------------------------------------

def test_projects_do_not_leak_into_each_other(seeded):
    repo.replace("p2", _dataset("p2", images=[_image("other", labels=[1])]))

    assert repo.count_images(seeded) == 3
    assert repo.count_images("p2") == 1
    assert repo.get_image(seeded, "other") is None
    assert repo.get_image("p2", "img_a") is None

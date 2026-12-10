"""Use the model-class HTTP handlers against a disposable, real manifest database."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from engine.api.datasets import (
    CreateDatasetClassRequest,
    DetectionAutoLabelApplyRequest,
    DetectionAutoLabelRunRequest,
    DetectionReviewRequest,
    ReplaceWithModelClassesRequest,
    apply_autolabel_detection,
    create_dataset_class,
    list_autolabel_detection_suggestions,
    run_autolabel_detection,
    save_detection_review,
    use_detection_model_classes,
)
from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import manifests, paths
from engine.services.dataset_autolabel_detection_service import dataset_autolabel_detection_service
from engine.services.dataset_service import dataset_service


class DatasetModelClassesTests(unittest.IsolatedAsyncioTestCase):
    project = "test-model-classes"
    football = ["ball", "goalkeeper", "player", "referee"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for override in (
            patch.object(paths, "WORKSPACE_ROOT", root),
            patch.dict(os.environ, {"VISIONFORGE_DB_PATH": str(root / "visionforge.db")}),
        ):
            override.start()
            self.addCleanup(override.stop)

    def seed(self, classes, labels=(), boxes=(), task="detection"):
        data = dataset_service.get_dataset(self.project)
        data["task"] = task
        data["classes"] = classes
        data["images"] = [{
            "id": "test-image", "path": "/fixture/frame.png", "split": "unassigned",
            "labels": list(labels), "boxes": list(boxes),
            "detection_done": False, "is_augmented": False, "augmentation_source_id": None,
        }]
        dataset_repository.replace(self.project, data)
        return data

    async def use_model(self, current, *, engine="football", model_size="football", class_names=None):
        return await use_detection_model_classes(self.project, ReplaceWithModelClassesRequest(
            engine=engine, model_size=model_size, expected_classes=current, class_names=class_names
        ))

    async def test_create_class_merges_existing_classes_and_preserves_other_annotations(self):
        current = [
            {"id": 5, "name": "ball", "color": "#112233"},
            {"id": 12, "name": "football"},
            {"id": 28, "name": "player"},
        ]
        boxes = [
            {"class_id": class_id, "x": x, "y": .3, "w": .2, "h": .1}
            for class_id, x in [(5, .1), (12, .4), (28, .7)]
        ]
        before = self.seed(current, labels=[5, 12, 28], boxes=boxes)
        before["images"][0].update(split="val", detection_done=True)
        dataset_repository.replace(self.project, before)
        request = CreateDatasetClassRequest(name="ball", source_ids=[5, 12], expected_classes=current)
        result = await create_dataset_class(self.project, request)
        target = result["class"]
        self.assertGreater(target["id"], 28)
        self.assertEqual(target["color"], "#112233")
        self.assertEqual(result["migrated_images"], 1)
        updated = dataset_service.get_dataset(self.project)
        self.assertEqual(updated["classes"], [current[2], target])
        self.assertEqual(updated["images"], [{**before["images"][0],
            "labels": [28, target["id"]],
            "boxes": [{**boxes[0], "class_id": target["id"]}, {**boxes[1], "class_id": target["id"]}, boxes[2]],
        }])
        self.assertEqual(dataset_service.classes_by_name(updated["classes"])["football"], target)
        late = dataset_service.update_image_boxes(self.project, "test-image", boxes)
        self.assertEqual(late["boxes"], updated["images"][0]["boxes"])
        with self.assertRaises(HTTPException):
            await create_dataset_class(self.project, request)

    async def test_create_class_with_no_migration_preserves_existing_labels(self):
        current = [{"id": 5, "name": "player"}]
        before = self.seed(current, labels=[5], task="classification")
        result = await create_dataset_class(self.project, CreateDatasetClassRequest(
            name="Spectator", expected_classes=current
        ))
        updated = dataset_service.get_dataset(self.project)
        self.assertEqual(result["migrated_images"], 0)
        self.assertEqual(updated["classes"], [*current, result["class"]])
        self.assertEqual(updated["images"], before["images"])

    async def test_use_only_selected_model_classes_and_keep_existing_annotations(self):
        current = [{"id": 5, "name": "player"}, {"id": 8, "name": "unused"}]
        box = {"class_id": 5, "x": 0.2, "y": 0.2, "w": 0.4, "h": 0.4}
        before = self.seed(current, boxes=[box])
        for invalid in ([], ["person"], ["referee"]):
            with self.assertRaises(HTTPException):
                await self.use_model(current, class_names=invalid)
            self.assertEqual(dataset_service.get_dataset(self.project), before)
        result = await self.use_model(current, class_names=[" REFEREE ", "player", "player"])
        self.assertEqual([cls["name"] for cls in result["classes"]], ["player", "referee"])
        self.assertEqual(result["classes"][0]["id"], 5)
        self.assertEqual(result["images"], before["images"])

    async def test_football_preserves_ids_geometry_and_color_and_drops_unused_class(self):
        current = [{"id": 5, "name": "Player ", "color": "#112233"}, {"id": 99, "name": "unused"}]
        boxes = [{"class_id": 5, "x": 0.2, "y": 0.2, "w": 0.4, "h": 0.4}]
        before = self.seed(current, [5], boxes)
        result = await self.use_model(current)
        self.assertEqual([cls["name"] for cls in result["classes"]], self.football)
        self.assertEqual(result["classes"][2], {"id": 5, "name": "player", "color": "#112233"})
        self.assertEqual(result["images"], before["images"])
        self.assertTrue(all(cls["id"] > 99 for cls in result["classes"] if cls["name"] != "player"))
        self.assertEqual(dataset_service.get_dataset(self.project)["classes"], result["classes"])

    async def test_incompatible_used_class_blocks_entire_change(self):
        current = [{"id": 4, "name": "custom"}, {"id": 5, "name": "player"}]
        initial = self.seed(current, [4])
        with self.assertRaises(HTTPException) as error:
            await self.use_model(current)
        self.assertIn("saved annotations use custom", error.exception.detail)
        self.assertEqual(dataset_service.get_dataset(self.project), initial)

    async def test_stale_review_unverified_model_and_wrong_task_do_not_replace(self):
        before = self.seed([{"id": 7, "name": "unused"}])
        for reviewed, model in [([], "football"), (before["classes"], "unverified")]:
            with self.assertRaises(HTTPException):
                await self.use_model(reviewed, model_size=model)
            self.assertEqual(dataset_service.get_dataset(self.project), before)
        before = self.seed(before["classes"], task="classification")
        with self.assertRaises(HTTPException):
            await self.use_model(before["classes"])
        self.assertEqual(dataset_service.get_dataset(self.project), before)

    async def test_duplicate_name_with_different_used_ids_is_not_merged(self):
        current = [{"id": 4, "name": "Player"}, {"id": 5, "name": "player"}]
        before = self.seed(current, [4, 5])
        with self.assertRaises(HTTPException) as error:
            await self.use_model(current)
        self.assertIn("player (multiple IDs)", error.exception.detail)
        self.assertEqual(dataset_service.get_dataset(self.project), before)

    async def test_known_yolo_uses_coco_and_retired_ids_are_not_reused(self):
        current = [{"id": 120, "name": "unused"}]
        self.seed(current)
        football = await self.use_model(current)
        coco = await self.use_model(football["classes"], engine="yolo", model_size="nano")
        self.assertEqual(len(coco["classes"]), 80)
        self.assertEqual(coco["classes"][0]["name"], "person")
        self.assertGreater(min(cls["id"] for cls in coco["classes"]), max(cls["id"] for cls in football["classes"]))

    async def test_pending_suggestions_are_remapped_on_read_after_replacement(self):
        current = [{"id": 3, "name": "person"}]
        self.seed(current)
        manifests.save_manifest(paths.get_dataset_autolabel_manifest_path(self.project), {
            "detection": {"by_model": {"football": {"test-image": {
                "status": "pending", "boxes": [
                    {"class_name": "player", "class_id": 2, "dataset_class_id": None, "has_dataset_class": False},
                    {"class_name": "person", "class_id": 0, "dataset_class_id": 3, "has_dataset_class": True},
                ],
            }}}},
        })
        result = await self.use_model(current)
        player_id = next(cls["id"] for cls in result["classes"] if cls["name"] == "player")
        listing = await list_autolabel_detection_suggestions(
            self.project, model_size="football", engine="football"
        )
        boxes = listing["suggestions"]["test-image"]["boxes"]
        self.assertEqual(boxes[0]["dataset_class_id"], player_id)
        self.assertTrue(boxes[0]["has_dataset_class"])
        self.assertIsNone(boxes[1]["dataset_class_id"])
        self.assertFalse(boxes[1]["has_dataset_class"])
        self.assertEqual(listing["suggestions"]["test-image"]["unmapped_boxes"], 1)

    async def test_filter_controls_inference_and_review_without_changing_box_indices(self):
        current = [{"id": 5, "name": "player"}, {"id": 8, "name": "referee"}]
        dataset = self.seed(current)
        frame = Path(self.tmp.name) / "frame.jpg"
        frame.write_bytes(b"test frame")
        dataset["images"][0]["path"] = str(frame)
        dataset_repository.replace(self.project, dataset)
        player = {"class_name": "player", "class_id": 2, "confidence": 0.9, "x": 0.2, "y": 0.2, "w": 0.4, "h": 0.4}
        referee = {"class_name": "referee", "class_id": 3, "confidence": 0.8, "x": 0.6, "y": 0.6, "w": 0.1, "h": 0.2}
        with patch.object(dataset_autolabel_detection_service, "_predict_boxes", return_value=[player, referee]):
            filtered_run = await run_autolabel_detection(self.project, DetectionAutoLabelRunRequest(
                engine="football", model_size="football", class_names=["referee"]
            ))
            self.assertEqual(filtered_run["boxes"], 1)
            stored = await list_autolabel_detection_suggestions(self.project, engine="football", model_size="football")
            self.assertEqual([box["class_name"] for box in stored["suggestions"]["test-image"]["boxes"]], ["referee"])
            await run_autolabel_detection(self.project, DetectionAutoLabelRunRequest(engine="football", model_size="football"))

        view = await list_autolabel_detection_suggestions(
            self.project, engine="football", model_size="football", class_names=["referee"]
        )
        item = view["suggestions"]["test-image"]
        self.assertEqual([box["source_box_index"] for box in item["boxes"]], [1])
        rejected_index = await apply_autolabel_detection(self.project, DetectionAutoLabelApplyRequest(
            engine="football", model_size="football", image_ids=["test-image"], class_names=["referee"], box_index=0
        ))
        self.assertEqual(rejected_index["boxes_accepted"], 0)
        accepted = await apply_autolabel_detection(self.project, DetectionAutoLabelApplyRequest(
            engine="football", model_size="football", image_ids=["test-image"], class_names=["referee"],
            box_index=item["boxes"][0]["source_box_index"], expected_suggestion_updated_at=item["updated_at"]
        ))
        self.assertEqual(accepted["boxes_accepted"], 1)
        self.assertEqual(dataset_service.get_dataset(self.project)["images"][0]["boxes"], [
            {"class_id": 8, "x": 0.6, "y": 0.6, "w": 0.1, "h": 0.2},
        ])
        remaining = await list_autolabel_detection_suggestions(self.project, engine="football", model_size="football")
        self.assertEqual([box["class_name"] for box in remaining["suggestions"]["test-image"]["boxes"]], ["player"])

    async def test_review_saves_all_remaining_boxes_after_correcting_one(self):
        classes = [{"id": 5, "name": "player"}, {"id": 8, "name": "referee"}]
        manual = {"class_id": 8, "x": .8, "y": .1, "w": .1, "h": .2}
        self.seed(classes, boxes=[manual])
        predictions = [
            {"class_id": 2, "class_name": "player", "x": x, "y": .1, "w": .1, "h": .2}
            for x in (.1, .4, .8)
        ]
        manifests.save_manifest(paths.get_dataset_autolabel_manifest_path(self.project), {
            "detection": {"by_model": {"football": {
                "test-image": {"status": "pending", "updated_at": "v1", "boxes": predictions},
            }}},
        })
        await apply_autolabel_detection(self.project, DetectionAutoLabelApplyRequest(
            engine="football", model_size="football", image_ids=["test-image"], box_index=0,
            override_class_id=8, expected_suggestion_updated_at="v1"
        ))
        request = DetectionReviewRequest(engine="football", model_size="football")
        reviewed = await save_detection_review(self.project, "test-image", request)
        corrected = {"class_id": 8, "x": .1, "y": .1, "w": .1, "h": .2}
        remaining = {"class_id": 5, "x": .4, "y": .1, "w": .1, "h": .2}
        self.assertTrue(reviewed["image"]["detection_done"])
        self.assertEqual(reviewed["image"]["boxes"], [manual, corrected, remaining])
        self.assertEqual(reviewed["boxes_accepted"], 1)
        repeated = await save_detection_review(self.project, "test-image", request)
        self.assertEqual(repeated["image"], reviewed["image"])
        self.assertEqual(repeated["boxes_accepted"], 0)

    async def test_review_keeps_empty_image_pending_and_preserves_unmapped_suggestions(self):
        self.seed([{"id": 5, "name": "goalkeeper"}])
        baseline = dataset_service.get_dataset(self.project)["images"][0]
        request = DetectionReviewRequest(engine="football", model_size="football")
        skipped = await save_detection_review(self.project, "test-image", request)
        self.assertFalse(skipped["image"]["detection_done"])
        self.assertEqual(skipped["image"], baseline)

        suggestion_path = paths.get_dataset_autolabel_manifest_path(self.project)
        manifests.save_manifest(suggestion_path, {
            "detection": {"by_model": {"football": {
                "test-image": {"status": "pending", "updated_at": "v1", "boxes": [
                    {"class_id": 2, "class_name": "player", "x": .4, "y": .1, "w": .1, "h": .2},
                ]},
            }}},
        })
        snapshot = manifests.load_manifest(suggestion_path)
        skipped = await save_detection_review(self.project, "test-image", request)
        self.assertEqual(skipped["boxes_accepted"], 0)
        self.assertEqual(skipped["unmapped_boxes"], 1)
        self.assertEqual(dataset_service.get_dataset(self.project)["images"][0], baseline)
        self.assertEqual(manifests.load_manifest(suggestion_path), snapshot)

    async def test_reopen_reviewed_image_with_suggestions_and_retry_failed_save(self):
        self.seed([{"id": 5, "name": "player"}])
        baseline = dataset_service.update_image_detection_status(self.project, "test-image", True)
        predictions = [
            {"class_id": 2, "class_name": "player", "x": .4, "y": .1, "w": .1, "h": .2},
            {"class_id": 3, "class_name": "referee", "x": .1, "y": .1, "w": .1, "h": .2},
        ]
        suggestion_path = paths.get_dataset_autolabel_manifest_path(self.project)
        manifests.save_manifest(suggestion_path, {
            "detection": {"by_model": {"football": {
                "test-image": {"status": "pending", "updated_at": "v1", "boxes": predictions},
            }}},
        })
        snapshot = manifests.load_manifest(suggestion_path)
        request = DetectionReviewRequest(engine="football", model_size="football", expected_suggestion_updated_at="v1")
        with patch.object(dataset_repository, "set_image_boxes", side_effect=OSError("test write failure")):
            with self.assertRaises(OSError):
                await save_detection_review(self.project, "test-image", request)
        self.assertEqual(dataset_service.get_dataset(self.project)["images"][0], baseline)
        self.assertEqual(manifests.load_manifest(suggestion_path), snapshot)
        reviewed = await save_detection_review(self.project, "test-image", request)
        self.assertEqual(reviewed["boxes_accepted"], 1)
        self.assertEqual(reviewed["unmapped_boxes"], 1)
        pending = await list_autolabel_detection_suggestions(
            self.project, engine="football", model_size="football", only_unlabeled=False
        )
        self.assertEqual([box["class_name"] for box in pending["suggestions"]["test-image"]["boxes"]], ["referee"])


if __name__ == "__main__":
    unittest.main()

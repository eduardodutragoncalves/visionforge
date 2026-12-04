"""Use the model-class HTTP handlers against a disposable, real manifest database."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from engine.api.datasets import (
    ReplaceWithModelClassesRequest,
    list_autolabel_detection_suggestions,
    use_detection_model_classes,
)
from engine.io import manifests, paths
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
            "id": "test-image", "path": "/fixture/frame.png",
            "labels": list(labels), "boxes": list(boxes),
            "detection_done": False, "is_augmented": False, "augmentation_source_id": None,
        }]
        manifests.save_manifest(paths.get_dataset_manifest_path(self.project), data, "dataset")
        return data

    async def use_model(self, current, *, engine="football", model_size="football"):
        return await use_detection_model_classes(self.project, ReplaceWithModelClassesRequest(
            engine=engine, model_size=model_size, expected_classes=current
        ))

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


if __name__ == "__main__":
    unittest.main()

"""Regression coverage for deleting selected labeled and unlabeled frames."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engine.io import manifests, paths
from engine.services.dataset_service import DatasetService


class DatasetDeleteTest(unittest.TestCase):
    def test_batch_deletes_only_selected_dataset_images(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(paths, "WORKSPACE_ROOT", Path(directory)):
            project = "delete-fixture"
            service = DatasetService()
            dataset_dir = paths.get_project_dataset_dir(project)
            dataset_dir.mkdir(parents=True)
            adjacent = dataset_dir.with_name("dataset-backup")
            adjacent.mkdir()
            other_project_file = adjacent / "kept-as-backup.jpg"
            other_project_file.write_bytes(b"backup")
            session = service.get_dataset(project)
            session["task"] = "detection"
            session["classes"] = [{"id": 0, "name": "player"}]
            for image_id, done, path in (
                ("pending", False, dataset_dir / "pending.jpg"),
                ("reviewed", True, dataset_dir / "reviewed.jpg"),
                ("unselected", True, dataset_dir / "unselected.jpg"),
                ("imported", False, other_project_file),
            ):
                if not path.exists():
                    path.write_bytes(b"synthetic")
                session["images"].append({
                    "id": image_id, "path": str(path), "split": "unassigned", "labels": [],
                    "boxes": [{"class_id": 0, "x": .1, "y": .1, "w": .2, "h": .2}] if done else [],
                    "detection_done": done, "is_augmented": False, "augmentation_source_id": None,
                })
            manifests.save_manifest(paths.get_dataset_manifest_path(project), session, "dataset")

            result = service.delete_images(project, ["pending", "reviewed", "imported", "reviewed", "missing"])
            self.assertEqual(result["deleted_ids"], ["pending", "reviewed", "imported"])
            self.assertEqual(result["missing_ids"], ["missing"])
            self.assertFalse((dataset_dir / "pending.jpg").exists())
            self.assertFalse((dataset_dir / "reviewed.jpg").exists())
            self.assertTrue((dataset_dir / "unselected.jpg").is_file())
            self.assertEqual(other_project_file.read_bytes(), b"backup")
            remaining = service.get_dataset(project)["images"]
            self.assertEqual([image["id"] for image in remaining], ["unselected"])
            self.assertEqual(remaining[0]["boxes"][0]["class_id"], 0)


if __name__ == "__main__":
    unittest.main()

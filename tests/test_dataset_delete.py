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


    def _setup_two_frames(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = temporary.name
        workspace = patch.object(paths, "WORKSPACE_ROOT", Path(directory))
        workspace.start()
        self.addCleanup(workspace.stop)
        project = "failure-fixture"
        service = DatasetService()
        dataset_dir = paths.get_project_dataset_dir(project)
        dataset_dir.mkdir(parents=True)
        dataset = service.get_dataset(project)
        dataset["task"] = "detection"
        for image_id, done in (("pending", False), ("reviewed", True)):
            path = dataset_dir / f"{image_id}.jpg"
            path.write_bytes(image_id.encode())
            dataset["images"].append({
                "id": image_id, "path": str(path), "labels": [], "boxes": [],
                "detection_done": done, "is_augmented": False, "augmentation_source_id": None,
            })
        manifests.save_manifest(paths.get_dataset_manifest_path(project), dataset, "dataset")
        return service, project, dataset_dir

    def test_precommit_error_keeps_rows_and_files_and_retry_succeeds(self):
        service, project, directory = self._setup_two_frames()
        with patch.object(manifests, "_upsert_to_sqlite", side_effect=OSError("test DB write failure")):
            with self.assertRaisesRegex(OSError, "test DB write failure"):
                service.delete_images(project, ["pending", "reviewed"])
        reopened = DatasetService().get_dataset(project)
        self.assertEqual([entry["id"] for entry in reopened["images"]], ["pending", "reviewed"])
        self.assertEqual((directory / "pending.jpg").read_bytes(), b"pending")
        self.assertEqual((directory / "reviewed.jpg").read_bytes(), b"reviewed")
        result = service.delete_images(project, ["pending", "reviewed"])
        self.assertEqual(result["deleted"], 2)
        self.assertEqual(result["cleanup_failed_ids"], [])
        self.assertFalse((directory / "pending.jpg").exists())

    def test_postcommit_marker_error_reports_removal_and_retains_files(self):
        service, project, directory = self._setup_two_frames()
        with patch.object(manifests, "_touch_marker", side_effect=OSError("test marker failure")):
            with self.assertLogs("VisionForge.Dataset", level="WARNING"):
                result = service.delete_images(project, ["pending", "reviewed"])
        self.assertTrue(result["cleanup_deferred"])
        self.assertEqual(result["deleted_ids"], ["pending", "reviewed"])
        self.assertEqual(DatasetService().get_dataset(project)["images"], [])
        self.assertTrue((directory / "pending.jpg").exists())
        self.assertTrue((directory / "reviewed.jpg").exists())
        retry = service.delete_images(project, ["pending", "reviewed"])
        self.assertEqual(retry["deleted"], 0)
        self.assertEqual(retry["missing_ids"], ["pending", "reviewed"])

    def test_cleanup_error_reports_retained_file_without_claiming_failure_to_remove_rows(self):
        service, project, directory = self._setup_two_frames()
        original = Path.unlink

        def unlink(path, *args, **kwargs):
            if path == directory / "pending.jpg":
                raise PermissionError("test cleanup failure")
            return original(path, *args, **kwargs)

        with patch.object(Path, "unlink", unlink):
            with self.assertLogs("VisionForge.Dataset", level="WARNING"):
                result = service.delete_images(project, ["pending", "reviewed"])
        self.assertEqual(result["deleted"], 2)
        self.assertEqual(result["cleanup_failed_ids"], ["pending"])
        self.assertFalse(result["cleanup_deferred"])
        self.assertEqual(service.get_dataset(project)["images"], [])
        self.assertTrue((directory / "pending.jpg").is_file())
        self.assertFalse((directory / "reviewed.jpg").exists())

    def test_do_not_delete_file_still_used_by_another_image(self):
        service, project, directory = self._setup_two_frames()
        dataset = service.get_dataset(project)
        dataset["images"][1]["path"] = dataset["images"][0]["path"]
        manifests.save_manifest(paths.get_dataset_manifest_path(project), dataset, "dataset")
        result = service.delete_images(project, ["pending"])
        self.assertEqual(result["deleted_ids"], ["pending"])
        self.assertEqual((directory / "pending.jpg").read_bytes(), b"pending")
        self.assertEqual([image["id"] for image in service.get_dataset(project)["images"]], ["reviewed"])


if __name__ == "__main__":
    unittest.main()

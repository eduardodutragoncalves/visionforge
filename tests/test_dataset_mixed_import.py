"""Exercise mixed ingestion and its SQLite commit boundary with disposable media."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from engine.io import manifests, paths
from engine.services.dataset_service import DatasetService


class MixedDatasetImportTest(unittest.IsolatedAsyncioTestCase):
    project = "test-import"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for override in (
            patch.object(paths, "WORKSPACE_ROOT", self.root / "workspace"),
            patch.dict(os.environ, {"VISIONFORGE_DB_PATH": str(self.root / "fixture.db")}),
        ):
            override.start()
            self.addCleanup(override.stop)
        self.service = DatasetService()
        self.input = self.root / "source"
        self.input.mkdir()
        self.still = self.input / "picture.png"
        Image.new("RGB", (32, 32), "red").save(self.still)
        self.clip = self.input / "game.avi"
        writer = cv2.VideoWriter(str(self.clip), cv2.VideoWriter_fourcc(*"MJPG"), 6, (32, 32))
        self.assertTrue(writer.isOpened(), "The installed OpenCV should support MJPG fixture creation")
        try:
            for number in range(6):
                writer.write(np.full((32, 32, 3), number * 30, dtype=np.uint8))
        finally:
            writer.release()
        self.broken = self.input / "bad.mp4"
        self.broken.write_bytes(b"not a video")
        self.existing = self.root / "previous.png"
        Image.new("RGB", (16, 16), "blue").save(self.existing)

    async def seed(self):
        await self.service.ingest_files(self.project, [str(self.existing)])
        dataset = self.service.get_dataset(self.project)
        dataset["task"] = "detection"
        dataset["classes"] = [{"id": 4, "name": "player"}]
        dataset["images"][0]["boxes"] = [{"class_id": 4, "x": .1, "y": .1, "w": .2, "h": .2}]
        dataset["images"][0]["detection_done"] = True
        manifests.save_manifest(paths.get_dataset_manifest_path(self.project), dataset, "dataset")
        return dataset["images"][0]

    def assert_sources_intact(self):
        for source in (self.still, self.clip, self.broken, self.existing):
            self.assertTrue(source.is_file())

    def assert_committed_media(self, prior, result):
        self.assertEqual((result["count"], result["images_count"], result["frames_count"], result["videos_count"]), (4, 1, 3, 1))
        self.assertEqual([Path(x["path"]).name for x in result["issues"]], ["bad.mp4"])
        current = DatasetService().get_dataset(self.project)
        self.assertEqual(len(current["images"]), 5)
        self.assertEqual(current["images"][0], prior)
        self.assertTrue(all(Path(image["path"]).is_file() for image in current["images"]))
        self.assert_sources_intact()

    async def test_mixed_folder_import_keeps_previous_labels_and_reports_bad_video(self):
        prior = await self.seed()
        result = await self.service.ingest_directories(self.project, [str(self.input)], frame_interval=2)
        self.assert_committed_media(prior, result)

    async def test_source_totals_record_each_folder_with_imported_media(self):
        another = self.root / "another, source"
        empty = self.root / "empty"
        another.mkdir()
        empty.mkdir()
        shutil.copyfile(self.still, another / "second.png")
        result = await self.service.ingest_directories(
            self.project, [str(self.input), str(another), str(empty)], frame_interval=2
        )
        sources = self.service.get_dataset(self.project)["sources"]
        self.assertEqual(result["count"], 5)
        self.assertEqual([item["path"] for item in sources if item["type"] == "directory"], [str(self.input), str(another)])
        self.assertEqual([item["path"] for item in sources if item["type"] == "video"], [str(self.clip)])

    async def test_precommit_failure_preserves_existing_and_rolls_back_new_files(self):
        prior = await self.seed()
        with patch.object(manifests, "_upsert_to_sqlite", side_effect=OSError("injected database error")):
            with self.assertRaisesRegex(OSError, "injected database error"):
                await self.service.ingest_directories(self.project, [str(self.input)], frame_interval=2)
        current = DatasetService().get_dataset(self.project)
        self.assertEqual(current["images"], [prior])
        on_disk = {path for path in paths.get_project_dataset_dir(self.project).rglob("*") if path.is_file()}
        self.assertEqual(on_disk, {Path(prior["path"])})
        self.assert_sources_intact()

    async def test_marker_failure_after_commit_preserves_referenced_files(self):
        prior = await self.seed()
        with patch.object(manifests, "_touch_marker", side_effect=OSError("injected marker error")):
            with self.assertLogs("VisionForge.IO", level="WARNING"):
                result = await self.service.ingest_directories(self.project, [str(self.input)], frame_interval=2)
        self.assert_committed_media(prior, result)

    async def test_multiple_videos_use_the_same_frame_interval(self):
        prior = await self.seed()
        another = self.input / "second.avi"
        shutil.copyfile(self.clip, another)
        result = await self.service.ingest_videos(
            self.project, [str(self.clip), str(another), str(self.broken)], frame_interval=3
        )
        self.assertEqual((result["count"], result["frames_count"], result["videos_count"]), (4, 4, 2))
        self.assertEqual([Path(issue["path"]).name for issue in result["issues"]], ["bad.mp4"])
        entries = DatasetService().get_dataset(self.project)["images"]
        self.assertEqual(entries[0], prior)
        self.assertEqual(len(entries), 5)
        self.assertTrue(all(Path(x["path"]).is_file() for x in entries))
        self.assertTrue(another.is_file())

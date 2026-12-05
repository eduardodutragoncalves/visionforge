"""Labeled detection imports preserve boxes, project classes, and train/val splits."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from engine.io import manifests, paths
from engine.services.dataset_labeled_import_service import dataset_labeled_import_service as importer
from engine.services.dataset_service import dataset_service


class LabeledDatasetImportTests(unittest.IsolatedAsyncioTestCase):
    project = "test-labeled-import"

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
        dataset = dataset_service.get_dataset(self.project)
        dataset["task"] = "detection"
        dataset["classes"] = [{"id": 17, "name": "player", "color": "#112233"}]
        manifests.save_manifest(paths.get_dataset_manifest_path(self.project), dataset, "dataset")
        image = io.BytesIO()
        Image.new("RGB", (32, 32), "green").save(image, format="PNG")
        self.image = image.getvalue()

    async def test_yolo_import_merges_player_classes_and_excludes_goal(self):
        source = self.root / "match.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("dataset/data.yaml", "names: [player1, player2, goal]\ndownload: echo ignored\n")
            archive.writestr("dataset/train/images/game.png", self.image)
            archive.writestr("dataset/train/labels/game.txt", "0 0.25 0.25 0.125 0.125\n1 0.75 0.75 0.125 0.125\n2 0.5 0.5 0.5 0.25\n")
            archive.writestr("dataset/valid/images/game.png", self.image)
        preview = importer.preview(str(source))
        self.assertEqual([entry["boxes"] for entry in preview["classes"]], [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "each source class"):
            await importer.import_file(self.project, preview["path"], preview["signature"], {0: "player"})
        self.assertEqual(dataset_service.get_dataset(self.project)["images"], [])
        imported = await importer.import_file(
            self.project, preview["path"], preview["signature"], {0: "player", 1: "PLAYER", 2: None}
        )
        self.assertEqual(imported, {"count": 2, "boxes": 2})
        dataset = dataset_service.get_dataset(self.project)
        self.assertEqual(dataset["classes"], [{"id": 17, "name": "player", "color": "#112233"}])
        train, val = dataset["images"]
        self.assertEqual((train["split"], val["split"]), ("train", "val"))
        self.assertTrue(train["detection_done"])
        self.assertFalse(val["detection_done"])
        self.assertEqual([entry["class_id"] for entry in train["boxes"]], [17, 17])
        self.assertEqual(train["boxes"][0]["x"], .1875)
        self.assertNotEqual(train["path"], val["path"])
        self.assertTrue(Path(train["path"]).is_file() and Path(val["path"]).is_file())

    async def test_ndjson_renames_annotations_and_retains_negative_frame(self):
        (self.root / "frame.png").write_bytes(self.image)
        source = self.root / "football.ndjson"
        records = [
            {"type": "dataset", "task": "detect", "name": "Football", "class_names": {"4": "player1", "9": "goal"}},
            {"type": "image", "file": "frame.png", "split": "test", "annotations": {"boxes": [[4, .5, .4, .2, .25]]}},
            {"type": "image", "file": "frame.png", "metadata": {"reviewed": True}, "annotations": {"boxes": [[9, .5, .5, .4, .4]]}},
        ]
        source.write_text("\n".join(map(json.dumps, records)))
        preview = importer.preview(str(source))
        result = await importer.import_file(
            self.project, preview["path"], preview["signature"], {4: "forward", 9: None}
        )
        self.assertEqual(result, {"count": 2, "boxes": 1})
        dataset = dataset_service.get_dataset(self.project)
        self.assertEqual([item["name"] for item in dataset["classes"]], ["player", "forward"])
        self.assertEqual(dataset["images"][0]["split"], "test")
        self.assertEqual(dataset["images"][0]["boxes"][0]["class_id"], dataset["classes"][1]["id"])
        self.assertEqual(dataset["images"][1]["boxes"], [])
        self.assertTrue(dataset["images"][1]["detection_done"])

    async def test_refuses_unsafe_paths_or_files_changed_after_preview(self):
        source = self.root / "match.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("data.yaml", "names: [person]\n")
            archive.writestr("images/frame.png", self.image)
            archive.writestr("../other.png", self.image)
        with self.assertRaisesRegex(ValueError, "outside"):
            importer.preview(str(source))

        with ZipFile(source, "w") as archive:
            archive.writestr("data.yaml", "names: [person]\n")
            archive.writestr("images/frame.png", self.image)
        preview = importer.preview(str(source))
        with source.open("ab") as archive:
            archive.write(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            await importer.import_file(self.project, preview["path"], preview["signature"], {0: "player"})
        self.assertEqual(dataset_service.get_dataset(self.project)["images"], [])

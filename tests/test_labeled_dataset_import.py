"""Labeled detection imports preserve boxes, project classes, and train/val splits."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

from PIL import Image

from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import paths
from engine.services import dataset_labeled_import_service as import_module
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
        dataset_repository.replace(self.project, dataset)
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
        self.assertEqual(imported, {"count": 1, "boxes": 2})
        dataset = dataset_service.get_dataset(self.project)
        self.assertEqual(dataset["classes"], [{"id": 17, "name": "player", "color": "#112233"}])
        train, = dataset["images"]
        self.assertEqual(train["split"], "train")
        self.assertTrue(train["detection_done"])
        self.assertEqual([entry["class_id"] for entry in train["boxes"]], [17, 17])
        self.assertEqual(train["boxes"][0]["x"], .1875)
        self.assertTrue(Path(train["path"]).is_file())

    async def test_ndjson_renames_annotations_and_skips_reviewed_empty_frame_with_single_class(self):
        (self.root / "frame.png").write_bytes(self.image)
        source = self.root / "football.ndjson"
        records = [
            {"type": "dataset", "task": "detect", "name": "Football", "class_names": {"4": "goalkeeper"}},
            {"type": "image", "file": "frame.png", "split": "test", "annotations": {"boxes": [[4, .5, .4, .2, .25]]}},
            {
                "type": "image", "file": "empty.png", "url": "https://cdn.ul.run/empty.png",
                "metadata": {"reviewed": True},
            },
        ]
        source.write_text("\n".join(map(json.dumps, records)))
        preview = importer.preview(str(source))
        with patch.object(import_module.opener, "open", return_value=io.BytesIO(self.image)) as download:
            result = await importer.import_file(
                self.project, preview["path"], preview["signature"], {4: "keeper"}
            )
        download.assert_not_called()
        self.assertEqual(result, {"count": 1, "boxes": 1})
        dataset = dataset_service.get_dataset(self.project)
        self.assertEqual([item["name"] for item in dataset["classes"]], ["player", "keeper"])
        image, = dataset["images"]
        self.assertEqual(image["split"], "test")
        self.assertEqual(image["boxes"][0]["class_id"], dataset["classes"][1]["id"])
        self.assertTrue(image["detection_done"])

    async def test_ndjson_downloads_only_matching_images_and_reports_progress(self):
        source = self.root / "remote.ndjson"
        image_url = "https://cdn.ul.run/frame.png?Expires=123&Signature=test"
        records = [
            {"type": "dataset", "task": "detect", "class_names": {"0": "player", "1": "goal"}},
            {
                "type": "image", "file": "goal.png", "url": "https://cdn.ul.run/goal.png",
                "annotations": {"boxes": [[1, .5, .5, .2, .2]]},
            },
            {
                "type": "image", "file": "frame.png", "url": image_url, "split": "val",
                "annotations": {"boxes": [[0, .5, .5, .2, .2], [1, .5, .5, .4, .4]]},
            },
            {"type": "image", "file": "empty.png", "url": "https://cdn.ul.run/empty.png"},
        ]
        source.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
        with (
            patch.object(import_module.opener, "open", return_value=io.BytesIO(self.image)) as download,
            patch.object(import_module.manager, "broadcast") as broadcast,
        ):
            preview = importer.preview(str(source))
            self.assertEqual([entry["image_count"] for entry in preview["classes"]], [1, 2])
            download.assert_not_called()
            result = await importer.import_file(
                self.project, preview["path"], preview["signature"], {0: "player", 1: None}, request_id="test-import",
            )

        download.assert_called_once()
        self.assertEqual(download.call_args.args[0].full_url, image_url)
        self.assertEqual([call.args for call in broadcast.await_args_list], [
            ("dataset/labeled_import_progress", {
                "project_id": self.project, "request_id": "test-import", "status": status,
                "processed": processed, "total": 1, "source_total": 3,
            }) for status, processed in [("downloading", 0), ("downloading", 1), ("saving", 1)]
        ])
        self.assertEqual(result, {"count": 1, "boxes": 1})
        image, = dataset_service.get_dataset(self.project)["images"]
        self.assertEqual(image["split"], "val")
        self.assertEqual(Path(image["path"]).read_bytes(), self.image)

    async def test_coco_converts_split_annotations_before_class_mapping(self):
        source = self.root / "match-coco.zip"
        game = {"id": 10, "file_name": "game.png", "width": 32, "height": 32}
        with ZipFile(source, "w") as archive:
            archive.writestr("dataset/images/train2017/game.png", self.image)
            archive.writestr("dataset/images/val2017/game.png", self.image)
            archive.writestr("dataset/images/val2017/unreviewed.png", self.image)
            archive.writestr("dataset/annotations/instances_train2017.json", json.dumps({
                "images": [game],
                "categories": [{"id": 17, "name": "player1"}, {"id": 44, "name": "goal"}],
                "annotations": [
                    {"image_id": 10, "category_id": 17, "bbox": [4, 8, 12, 16]},
                    {"image_id": 10, "category_id": 44, "bbox": [16, 8, 20, 12]},
                ],
            }))
            archive.writestr("dataset/annotations/instances_val2017.json", json.dumps({
                "images": [game],
                "categories": [{"id": 17, "name": "player2"}],
                "annotations": [{"image_id": 10, "category_id": 17, "bbox": [0, 0, 8, 12]}],
            }))

        preview = importer.preview(str(source))
        self.assertEqual((preview["format"], preview["image_count"], preview["box_count"]), ("coco", 3, 3))
        self.assertEqual({row["name"]: row["boxes"] for row in preview["classes"]}, {"player1": 1, "player2": 1, "goal": 1})
        mapping = {row["id"]: None if row["name"] == "goal" else "player" for row in preview["classes"]}
        result = await importer.import_file(self.project, preview["path"], preview["signature"], mapping)

        self.assertEqual(result, {"count": 2, "boxes": 2})
        train, val = dataset_service.get_dataset(self.project)["images"]
        self.assertEqual([train["split"], val["split"]], ["train", "val"])
        self.assertEqual(train["boxes"], [{"class_id": 17, "x": .125, "y": .25, "w": .375, "h": .5}])
        self.assertEqual(val["boxes"], [{"class_id": 17, "x": 0, "y": 0, "w": .25, "h": .375}])

    async def test_pascal_voc_preserves_boxes_and_image_set(self):
        source = self.root / "match-voc.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("VOC2012/JPEGImages/frame.png", self.image)
            archive.writestr("VOC2012/ImageSets/Main/val.txt", "frame\n")
            archive.writestr("VOC2012/Annotations/frame.xml", """
                <annotation><filename>frame.png</filename><size><width>32</width><height>32</height></size>
                <object><name>referee</name><difficult>1</difficult><bndbox>
                <xmin>5</xmin><ymin>9</ymin><xmax>12</xmax><ymax>24</ymax>
                </bndbox></object></annotation>
            """.strip())

        preview = importer.preview(str(source))
        self.assertEqual((preview["format"], preview["box_count"]), ("voc", 1))
        await importer.import_file(self.project, preview["path"], preview["signature"], {0: "player"})
        image = dataset_service.get_dataset(self.project)["images"][0]
        self.assertEqual(image["split"], "val")
        self.assertTrue(image["detection_done"])
        self.assertEqual(image["boxes"], [{"class_id": 17, "x": .125, "y": .25, "w": .25, "h": .5}])

    async def test_classification_folder_import_keeps_splits_and_remaps_labels(self):
        dataset = dataset_service.get_dataset(self.project)
        dataset["task"] = "classification"
        dataset_repository.replace(self.project, dataset)
        source = self.root / "classification.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("train/player1/game.png", self.image)
            archive.writestr("valid/player2/game.png", self.image)
            archive.writestr("test/goal/game.png", self.image)
        preview = importer.preview(str(source), "classification")
        self.assertEqual(preview["format"], "folders")
        self.assertEqual(sum(item["image_count"] for item in preview["classes"]), 3)
        mapping = {entry["id"]: None if entry["name"] == "goal" else "player" for entry in preview["classes"]}
        result = await importer.import_file(self.project, preview["path"], preview["signature"], mapping)
        self.assertEqual(result, {"count": 2, "boxes": 0, "labels": 2})
        images = {entry["split"]: entry for entry in dataset_service.get_dataset(self.project)["images"]}
        self.assertEqual(images["train"]["labels"], [17])
        self.assertEqual(images["val"]["labels"], [17])
        self.assertNotIn("test", images)

    def test_catalog_search_uses_project_classification_task(self):
        def list_datasets(request, timeout):
            query = parse_qs(urlsplit(request.full_url).query)
            self.assertEqual(query["task"], ["classify"])
            return io.BytesIO(json.dumps({"datasets": [
                {"owner": "team", "dataset": "positions", "task": "classify"},
                {"owner": "team", "dataset": "boxes", "task": "detect"},
            ], "hasMore": False}).encode())
        with patch.object(import_module.opener, "open", side_effect=list_datasets):
            result = importer.search("ultralytics", "Soccer", None, task="classification")
        self.assertEqual([item["slug"] for item in result["datasets"]], ["positions"])

    def test_tables_get_specific_import_feedback(self):
        source = self.root / "stats.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("database.sqlite", b"")
        with self.assertRaisesRegex(ValueError, "tables or databases"):
            importer.preview(str(source))

    def test_kaggle_format_requires_complete_listing_to_rule_out_detection(self):
        def list_files(request, timeout):
            page = parse_qs(urlsplit(request.full_url).query).get("pageToken")
            if page:
                names = ["train/images/game.jpg", "train/_annotations.coco.json"]
                token = ""
            else:
                names = ["metadata.csv"]
                token = "second-page"
            return io.BytesIO(json.dumps({
                "datasetFiles": [{"name": name} for name in names], "nextPageToken": token,
            }).encode())

        with patch.object(import_module.opener, "open", side_effect=list_files) as read:
            self.assertEqual(importer._kaggle_format("owner", "dataset", {}), "coco")
            self.assertEqual(read.call_count, 2)

    def test_ultralytics_pagination_gives_copies_a_stable_metadata_key(self):
        def list_models(request, timeout):
            query = parse_qs(urlsplit(request.full_url).query)
            offset = int(query["offset"][0])
            item = {
                "owner": f"owner-{offset}", "dataset": "football-player", "name": "Football player",
                "description": "Detection of players", "imageCount": 11800, "classCount": 2,
                "classNames": ["player", "referee"], "totalBytes": 1704276055,
            }
            return io.BytesIO(json.dumps({
                "datasets": [item, {**item, "dataset": "different", "totalBytes": 1704276056}],
                "hasMore": offset == 0,
            }).encode())

        with patch.object(import_module.opener, "open", side_effect=list_models):
            first = importer.search("ultralytics", "Football player", None)
            second = importer.search("ultralytics", "Football player", None, first["next_page"])
        self.assertEqual(first["next_page"], 2)
        self.assertIsNone(second["next_page"])
        self.assertNotEqual(first["datasets"][0]["owner"], second["datasets"][0]["owner"])
        self.assertEqual(first["datasets"][0]["duplicate_key"], second["datasets"][0]["duplicate_key"])
        self.assertNotEqual(first["datasets"][0]["duplicate_key"], first["datasets"][1]["duplicate_key"])

    def test_kaggle_paginates_all_results_in_an_upstream_page(self):
        def list_datasets(request, timeout):
            query = parse_qs(urlsplit(request.full_url).query)
            page = int(query["page"][0])
            rows = [{"ref": f"owner/item-{i}"} for i in range(20)] if page == 1 else [{"ref": "owner/item-20"}]
            return io.BytesIO(json.dumps(rows).encode())

        with patch.object(import_module.opener, "open", side_effect=list_datasets), patch.object(importer, "_kaggle_inspect", return_value={"format_hint": "yolo", "classes": None, "classes_complete": False}):
            pages = [importer.search("kaggle", "football yolo", None, page) for page in range(1, 4)]
        self.assertEqual([row["slug"] for page in pages for row in page["datasets"]], [f"item-{i}" for i in range(21)])
        self.assertEqual([page["next_page"] for page in pages], [2, 3, None])

    async def test_kaggle_download_converts_polygon_labels_alongside_detection_boxes(self):
        source = io.BytesIO()
        with ZipFile(source, "w") as archive:
            archive.writestr("data.yaml", "names: [player, referee]\n")
            archive.writestr("valid/images/frame.png", self.image)
            archive.writestr("valid/labels/frame.txt", "0 .5 .5 .25 .125\n1 .125 .25 .5 .25 .375 .75\n")
        source.seek(0)
        with patch.object(import_module.opener, "open", return_value=source):
            preview = importer.download(self.project, "kaggle", "club", "match", None)

        self.assertEqual((preview["format"], preview["image_count"], preview["box_count"]), ("yolo", 1, 2))
        result = await importer.import_file(
            self.project, preview["path"], preview["signature"], {0: "player", 1: "player"},
        )

        self.assertEqual(result, {"count": 1, "boxes": 2})
        frame, = dataset_service.get_dataset(self.project)["images"]
        self.assertEqual(frame["split"], "val")
        self.assertEqual(frame["boxes"], [
            {"class_id": 17, "x": .375, "y": .4375, "w": .25, "h": .125},
            {"class_id": 17, "x": .125, "y": .25, "w": .375, "h": .5},
        ])

    def test_yolo_preview_rejects_invalid_polygons_and_pose_annotations(self):
        source = self.root / "labels.zip"
        for config, label in (
            ("", "0 .125 .25 .5 .25 .375"),
            ("", "0 .125 .25 50 .25 .375 .75"),
            ("", "0 .125 .25 .125 .5 .125 .75"),
            ("kpt_shape: [2, 2]\n", "0 .5 .5 .25 .25 .125 .25 .375 .75"),
        ):
            with self.subTest(config=config, label=label):
                with ZipFile(source, "w") as archive:
                    archive.writestr("data.yaml", "names: [player]\n" + config)
                    archive.writestr("images/frame.png", self.image)
                    archive.writestr("labels/frame.txt", label)
                with self.assertRaisesRegex(ValueError, "labels/frame.txt"):
                    importer.preview(str(source))

    async def test_catalog_history_is_saved_only_after_import_and_is_project_scoped(self):
        source = io.BytesIO()
        with ZipFile(source, "w") as archive:
            archive.writestr("data.yaml", "names: [player]\n")
            archive.writestr("images/frame.png", self.image)
            archive.writestr("labels/frame.txt", "0 0.5 0.5 0.2 0.2\n")
        source.seek(0)
        with patch.object(import_module.opener, "open", return_value=source):
            preview = importer.download(self.project, "kaggle", "club", "players", None)
        self.assertEqual(dataset_service.get_dataset(self.project)["sources"], [])

        await importer.import_file(self.project, preview["path"], preview["signature"], {0: "player"})
        Path(preview["path"]).unlink()

        register, = dataset_service.get_dataset(self.project)["sources"]
        self.assertEqual(register["labeled_dataset"], {
            "name": "club/players",
            "format": "yolo",
            "task": "detection",
            "image_count": 1,
            "box_count": 1,
            "catalog": {
                "provider": "kaggle", "owner": "club", "slug": "players",
                "url": "https://www.kaggle.com/datasets/club/players",
            },
        })
        self.assertEqual(dataset_service.get_dataset("different-project")["sources"], [])

    async def test_import_skips_existing_image_content_and_keeps_its_annotations(self):
        def bitmap(color):
            buffer = io.BytesIO()
            Image.new("RGB", (32, 32), color).save(buffer, format="BMP")
            return buffer.getvalue()

        async def import_zip(name, target_class, images, box):
            path = self.root / name
            with ZipFile(path, "w") as archive:
                archive.writestr("data.yaml", f"names: [{target_class}]\n")
                for stem, image in images.items():
                    archive.writestr(f"images/{stem}.bmp", image)
                    archive.writestr(f"labels/{stem}.txt", box + "\n")
            preview = importer.preview(str(path))
            return await importer.import_file(self.project, preview["path"], preview["signature"], {0: target_class})

        green, blue = bitmap("green"), bitmap("blue")
        self.assertEqual(len(green), len(blue))
        await import_zip("first.zip", "player", {"frame": green}, "0 0.25 0.25 0.25 0.25")
        original, = dataset_service.get_dataset(self.project)["images"]

        result = await import_zip("second.zip", "referee", {"different-name": green, "frame": blue}, "0 0.75 0.75 0.25 0.25")
        self.assertEqual(result, {"count": 1, "boxes": 1, "skipped_duplicates": 1})
        dataset = dataset_service.get_dataset(self.project)
        self.assertEqual(dataset["images"][0], original)
        self.assertEqual(Path(dataset["images"][1]["path"]).read_bytes(), blue)
        self.assertEqual(dataset["sources"][-1]["labeled_dataset"]["image_count"], 1)

        result = await import_zip("all-duplicates.zip", "goalkeeper", {"copied": green}, "0 0.5 0.5 0.5 0.5")
        self.assertEqual(result, {"count": 0, "boxes": 0, "skipped_duplicates": 1})
        self.assertEqual(dataset_service.get_dataset(self.project), dataset)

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

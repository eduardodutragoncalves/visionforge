"""Catalog search returns each dataset's classes and ranks by the classes asked for."""

import io
import json
import unittest
from email.message import Message
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from engine.services import catalog_http, dataset_labeled_import_service as import_module, roboflow_catalog
from engine.services.catalog_classes import class_names, folder_classes, rank_by_classes, wanted_classes
from engine.services.dataset_labeled_import_service import dataset_labeled_import_service as importer


def _json(payload):
    return io.BytesIO(json.dumps(payload).encode())


class ClassNamesTests(unittest.TestCase):
    def test_every_provider_shape_becomes_an_ordered_name_list(self):
        self.assertEqual(class_names(["player", " ball ", "", "Player"]), ["player", "ball"])
        self.assertEqual(class_names({"1": "ball", "0": "player"}), ["player", "ball"])
        self.assertEqual(class_names({"player": 900, "ball": 40}), ["player", "ball"])
        self.assertEqual(class_names([{"id": 2, "name": "ball"}, {"id": 1, "name": "player"}]), ["player", "ball"])
        self.assertIsNone(class_names(None))
        self.assertIsNone(class_names([]))

    def test_classification_folders_skip_split_and_reserved_directories(self):
        names = ["train/Cat/1.jpg", "train/dog/2.jpg", "val/cat/3.jpg", "images/4.jpg", "README.md"]
        self.assertEqual(folder_classes(names), ["Cat", "dog"])


class RankingTests(unittest.TestCase):
    def test_most_matches_first_then_unknown_before_known_misses(self):
        datasets = [
            {"slug": "none", "classes": ["car"]},
            {"slug": "unknown", "classes": None},
            {"slug": "two", "classes": ["Players", "ball"]},
            {"slug": "four", "classes": ["player", "ball", "referee", "goal_keeper"]},
            {"slug": "one", "classes": ["referees"]},
        ]
        wanted = wanted_classes(["player", "Ball", "referee", "goal-keeper", "players"])
        self.assertEqual(wanted, ["player", "Ball", "referee", "goal-keeper"])

        ranked = rank_by_classes(datasets, wanted)

        self.assertEqual([d["slug"] for d in ranked], ["four", "two", "one", "unknown", "none"])
        self.assertEqual(ranked[1]["matched_classes"], ["player", "Ball"])

    def test_without_wanted_classes_order_and_shape_are_unchanged(self):
        datasets = [{"slug": "a", "classes": None}]
        self.assertIs(rank_by_classes(datasets, []), datasets)

    def test_classes_alone_become_the_search_terms(self):
        def search(request, timeout):
            query = parse_qs(urlsplit(request.full_url).query)
            self.assertEqual(query["q"], ["player ball"])
            return _json({"datasets": [
                {"owner": "o", "dataset": "a", "classNames": ["ball"]},
                {"owner": "o", "dataset": "b", "classNames": ["ball", "player"]},
            ], "hasMore": False})

        with patch.object(import_module.opener, "open", side_effect=search):
            result = importer.search("ultralytics", "", None, classes=["player", "ball"])
        self.assertEqual([d["slug"] for d in result["datasets"]], ["b", "a"])
        self.assertEqual(result["datasets"][0]["classes"], ["ball", "player"])
        self.assertTrue(result["datasets"][0]["classes_complete"])

    def test_a_search_needs_a_theme_or_a_class(self):
        with self.assertRaisesRegex(ValueError, "theme or at least one class"):
            importer.search("ultralytics", "  ", None, classes=[" "])


class KaggleClassesTests(unittest.TestCase):
    def _redirect(self, url):
        headers = Message()
        headers["Location"] = "https://storage.googleapis.com/bucket/signed"
        return HTTPError(url, 302, "Found", headers, io.BytesIO())

    def test_yolo_classes_come_from_one_small_file_not_the_archive(self):
        requested = []

        def kaggle(request, timeout):
            url = request.full_url
            requested.append(url)
            if "/datasets/list/" in url:
                return _json({"datasetFiles": [
                    {"name": "set/train/images/a.jpg"}, {"name": "set/data.yaml"},
                ], "nextPageToken": ""})
            if url.startswith("https://storage.googleapis.com/"):
                return io.BytesIO(b"nc: 2\nnames: ['ball', 'player']\n")
            self.assertEqual(parse_qs(urlsplit(url).query)["fileName"], ["set/data.yaml"])
            raise self._redirect(url)

        # One opener serves both the Kaggle API and the signed storage redirect.
        self.assertIs(import_module.opener, catalog_http.opener)
        with patch.object(import_module.opener, "open", side_effect=kaggle):
            details = importer._kaggle_inspect("owner", "set", {})

        self.assertEqual(details, {"format_hint": "yolo", "classes": ["ball", "player"], "classes_complete": True})
        self.assertFalse(any(url.rstrip("/").endswith("/datasets/download/owner/set") for url in requested))

    def test_unreadable_class_file_leaves_classes_unknown(self):
        def kaggle(request, timeout):
            if "/datasets/list/" in request.full_url:
                return _json({"datasetFiles": [{"name": "a.jpg"}, {"name": "data.yaml"}], "nextPageToken": ""})
            raise HTTPError(request.full_url, 403, "Forbidden", Message(), io.BytesIO())

        with patch.object(import_module.opener, "open", side_effect=kaggle):
            details = importer._kaggle_inspect("owner", "set", {})
        self.assertEqual(details, {"format_hint": "yolo", "classes": None, "classes_complete": False})

    def test_folder_classes_are_partial_when_the_listing_is(self):
        def kaggle(request, timeout):
            return _json({"datasetFiles": [{"name": "train/cat/1.jpg"}, {"name": "val/dog/2.jpg"}],
                          "nextPageToken": "more"})

        with patch.object(import_module.opener, "open", side_effect=kaggle):
            details = importer._kaggle_inspect("owner", "pets", {})
        self.assertEqual(details["classes"], ["cat", "dog"])
        self.assertFalse(details["classes_complete"])


class RoboflowClassesTests(unittest.TestCase):
    def test_dataset_results_carry_classes_and_references_stay_locators(self):
        entries = {"results": [
            {"name": "Teams", "type": "object-detection", "url": "https://universe.roboflow.com/qa/teams/dataset/3"},
            {"name": "Ball", "type": "object-detection", "classes": {"ball": 5},
             "url": "https://universe.roboflow.com/qa/ball/dataset/1"},
        ], "hasMore": False}
        project = ({"type": "object-detection", "classes": {"player": 120, "referee": 9}}, [])
        with patch.object(roboflow_catalog, "_get", return_value=entries), patch.object(
            roboflow_catalog, "_project_data", return_value=project,
        ) as project_call:
            results, _ = roboflow_catalog.universe_search("soccer", "detection", 1, "dataset", "key")
            models, _ = roboflow_catalog.universe_search("soccer", "detection", 1, "model", "key")

        self.assertEqual([item["classes"] for item, _ in results], [["player", "referee"], ["ball"]])
        self.assertEqual(project_call.call_count, 1)  # only the dataset without inline classes
        self.assertNotIn("classes", results[0][1])
        self.assertNotIn("classes", models[0][0])


if __name__ == "__main__":
    unittest.main()

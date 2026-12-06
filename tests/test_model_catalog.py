"""Imported detection models retain weights and can map classes to project labels."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import paths
from engine.services.dataset_service import dataset_service
from engine.services.inference_service import inference_service
from engine.services.model_catalog_service import model_catalog_service


class ModelCatalogTests(unittest.TestCase):
    def test_import_mapping_merges_label_ids_and_can_be_edited(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(paths, "WORKSPACE_ROOT", root), patch.dict(os.environ, {"VISIONFORGE_DB_PATH": str(root / "test.db")}):
                dataset = dataset_service.get_dataset("qa-model")
                dataset["task"] = "detection"
                dataset["classes"] = [{"id": 17, "name": "Player"}, {"id": 55, "name": "Referee"}]
                dataset_repository.replace("qa-model", dataset)

                names = {0: "Player1", 1: "Player2", 2: "Goal"}

                def inspect(source, destination, task):
                    destination.write_bytes(b"validated checkpoint")
                    return names

                weights = root / "model.pt"
                weights.write_bytes(b"downloaded checkpoint")
                with patch("engine.services.model_catalog_service._validate_checkpoint", side_effect=inspect):
                    preview = model_catalog_service.preview_file("qa-model", str(weights))
                variant = model_catalog_service.register(
                    "qa-model", preview["import_id"], {0: "Player", 1: "player", 2: None},
                )
                location = paths.get_variant_dir("qa-model", variant["id"])
                self.assertEqual((location / "model.pt").read_bytes(), b"validated checkpoint")

                predictions = [{"class_id": i, "class_name": name} for i, name in names.items()]
                mapped = inference_service._map_model_classes(location, predictions)
                self.assertEqual(mapped, [{"class_id": 17, "class_name": "Player"}] * 2)

                model_catalog_service.update_mapping("qa-model", variant["id"], {0: "Referee", 1: "player", 2: None})
                mapped = inference_service._map_model_classes(location, predictions)
                self.assertEqual(mapped[0], {"class_id": 55, "class_name": "Referee"})
                self.assertEqual(mapped[1], {"class_id": 17, "class_name": "Player"})
                self.assertEqual((location / "model.pt").read_bytes(), b"validated checkpoint")

    def test_classification_merge_sums_all_source_probabilities(self):
        player = {"class_id": 8, "class_name": "Player"}
        referee = {"class_id": 4, "class_name": "Referee"}
        predictions = inference_service._map_classification([0.25, 0.3, 0.4, 0.05], {
            "0": player, "1": player, "2": referee, "3": None,
        })
        self.assertEqual([prediction["class_name"] for prediction in predictions], ["Player", "Referee"])
        self.assertAlmostEqual(predictions[0]["confidence"], 0.55)

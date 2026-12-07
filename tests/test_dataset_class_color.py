"""Project-scoped class colors round-trip through the API and SQLite."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
import httpx

from engine.api.datasets import router
from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import paths
from engine.services.dataset_service import DatasetService


class DatasetClassColorTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        for override in (
            patch.object(paths, "WORKSPACE_ROOT", Path(workspace.name)),
            patch.dict("os.environ", {"VISIONFORGE_DB_PATH": str(Path(workspace.name) / "test.db")}),
        ):
            override.start()
            self.addCleanup(override.stop)
        app = FastAPI()
        app.include_router(router)
        self.transport = httpx.ASGITransport(app=app)
        service = DatasetService()
        for project in ["one", "two"]:
            data = service.get_dataset(project)
            data["task"] = "detection"
            data["classes"] = [{"id": 6, "name": "player", "color": "#22cc88"}, {"id": 7, "name": "ball", "color": "#ffffff"}]
            data["images"] = [{
                "id": "example", "path": "/fixture/test.jpg", "labels": [6],
                "boxes": [{"class_id": 6, "x": .1, "y": .2, "w": .3, "h": .4}],
                "detection_done": True, "is_augmented": False, "augmentation_source_id": None,
            }]
            dataset_repository.replace(project, data)

    async def test_color_persists_and_changes_only_the_target_project_class(self):
        before = DatasetService().get_dataset("one")
        async with httpx.AsyncClient(transport=self.transport, base_url="http://test") as client:
            r = await client.patch("/projects/one/dataset/classes/6/color", json={"color": "#FACC15"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"id": 6, "name": "player", "color": "#facc15"})
        reloaded = DatasetService().get_dataset("one")
        self.assertEqual(reloaded["classes"][0]["color"], "#facc15")
        self.assertEqual(reloaded["classes"][1], before["classes"][1])
        self.assertEqual(reloaded["images"], before["images"])
        self.assertEqual(DatasetService().get_dataset("two")["classes"], before["classes"])

    async def test_invalid_or_missing_class_does_not_change_project(self):
        before = DatasetService().get_dataset("one")
        async with httpx.AsyncClient(transport=self.transport, base_url="http://test") as client:
            for class_id, color in [(6, "red"), (6, "#GGHHII"), (999, "#ffffff")]:
                r = await client.patch(f"/projects/one/dataset/classes/{class_id}/color", json={"color": color})
                self.assertEqual(r.status_code, 400)
        self.assertEqual(DatasetService().get_dataset("one"), before)


if __name__ == "__main__":
    unittest.main()

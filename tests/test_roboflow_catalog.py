"""Roboflow restricts catalog entries by project task and reads authorized weights links."""

import io
import json
import unittest
from email.message import Message
from unittest.mock import patch

from engine.services import roboflow_catalog


class RoboflowCatalogTests(unittest.TestCase):
    def test_universe_checks_task_before_returning_dataset_and_model_results(self):
        entries = {"results": [
            {"name": "Teams", "type": "dataset", "url": "https://universe.roboflow.com/qa/teams/dataset/3"},
            {"name": "Players", "type": "object-detection", "url": "https://universe.roboflow.com/qa/players/model/2"},
        ], "hasMore": True}
        with patch.object(roboflow_catalog, "_get", return_value=entries) as request, patch.object(
            roboflow_catalog, "_project_data", return_value=({"type": "classification"}, []),
        ):
            classified, more = roboflow_catalog.universe_search("Soccer", "classification", 2, "dataset", "test-key")
            request.assert_called_with("universe/search", "test-key", q="classification Soccer", type="dataset", limit=12, page=2)
            detected, _ = roboflow_catalog.universe_search("Soccer", "detection", 1, "model", "test-key")
        self.assertTrue(more)
        self.assertEqual([ref for _, ref in classified], [{"owner": "qa", "slug": "teams", "version": 3}])
        self.assertEqual([ref for _, ref in detected], [{"owner": "qa", "slug": "players", "version": 2}])

    def test_weights_tool_uses_workspace_model_and_returns_signed_url(self):
        calls = []

        def respond(request, timeout):
            data = json.loads(request.data)
            calls.append(data)
            self.assertEqual(request.get_header("X-api-key"), "test-key")
            if data["method"] == "initialize":
                result = {"id": 1, "result": {"protocolVersion": "2025-06-18"}}
            elif data["method"] == "tools/call":
                self.assertEqual(request.get_header("Mcp-session-id"), "test-session")
                result = {"id": 2, "result": {"structuredContent": {
                    "download_url": "https://storage.googleapis.com/model/weights.pt",
                }}}
            else:
                result = {}
            stream = io.BytesIO(json.dumps(result).encode())
            stream.headers = Message()
            stream.headers["Content-Type"] = "application/json"
            stream.headers["Mcp-Session-Id"] = "test-session"
            return stream

        with patch.object(roboflow_catalog.opener, "open", side_effect=respond):
            url = roboflow_catalog._weights_rpc("qa/players", "players/2", "test-key")
        self.assertEqual(url, "https://storage.googleapis.com/model/weights.pt")
        self.assertEqual(calls[-1]["params"]["arguments"], {"project_id": "qa/players", "model_id": "players/2"})

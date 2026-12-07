"""API-level regression tests for bugs found in review, plus dataset-version coverage."""

import asyncio
import json
import time

import pytest

from engine.db.repositories.dataset_repository import dataset_repository


@pytest.fixture
def dataset_project(client, project, sample_images):
    response = client.post(f"/projects/{project['id']}/dataset/ingest/files", json={"paths": sample_images})
    assert response.status_code == 200, response.text
    return project


def _image_ids(client, project_id):
    return [image["id"] for image in client.get(f"/projects/{project_id}/dataset/images").json()]


# --- dataset ------------------------------------------------------------------

def test_get_dataset_of_unknown_project_is_404_and_creates_nothing(client):
    """Regression: the lazy create inserted dataset rows for any id it was asked about."""
    response = client.get("/projects/nope1234/dataset")

    assert response.status_code == 404
    assert dataset_repository.exists("nope1234") is False


def test_duplicate_class_ids_are_rejected_with_400(client, project):
    """Regression: reached SQLite as an IntegrityError and answered 500."""
    response = client.put(
        f"/projects/{project['id']}/dataset/classes",
        json={"classes": [{"id": 3, "name": "cat"}, {"id": 3, "name": "dog"}]},
    )
    assert response.status_code == 400
    assert "Duplicate class id" in response.json()["detail"]


def test_auto_assigned_class_id_never_collides_with_an_explicit_one(client, project):
    """`next_id` ignored client-supplied ids, so [new, {id: 0}] assigned 0 twice."""
    response = client.put(
        f"/projects/{project['id']}/dataset/classes",
        json={"classes": [{"name": "auto"}, {"id": 0, "name": "explicit"}]},
    )
    assert response.status_code == 200, response.text
    ids = [cls["id"] for cls in response.json()["classes"]]
    assert len(ids) == len(set(ids))
    assert 0 in ids


async def test_deleting_a_project_removes_its_dataset_rows(dataset_project, isolated_workspace):
    """Regression: only the JSON documents were swept; the relational rows lived on.

    Called on this test's own loop rather than through TestClient: the deletion is a
    background task, and TestClient (without lifespan) tears its loop down as soon
    as the response is sent, cancelling the task before it runs.
    """
    from engine.api import projects as projects_api
    from engine.core import tasks
    from engine.io import paths

    project_id = dataset_project["id"]
    assert dataset_repository.exists(project_id)

    result = await projects_api.delete_project(project_id)
    assert result["status"] == "delete_started"
    await asyncio.gather(*list(tasks._background_tasks))

    assert dataset_repository.exists(project_id) is False
    assert dataset_repository.count_images(project_id) == 0
    assert not paths.get_project_dir(project_id).exists()


# --- dataset versions (previously untested) -------------------------------------

def _label_all(client, project_id, class_id):
    for image_id in _image_ids(client, project_id):
        response = client.put(
            f"/projects/{project_id}/dataset/images/{image_id}/labels", json={"labels": [class_id]}
        )
        assert response.status_code == 200, response.text


def test_dataset_version_lifecycle(client, dataset_project):
    project_id = dataset_project["id"]
    client.put(f"/projects/{project_id}/dataset/classes", json={"classes": [{"name": "red"}, {"name": "blue"}]})
    _label_all(client, project_id, 0)

    assert client.get(f"/projects/{project_id}/dataset/versions").json() == {"versions": []}

    created = client.post(
        f"/projects/{project_id}/dataset/versions/classification", json={"name": "v1", "seed": 7}
    )
    assert created.status_code == 200, created.text
    version = created.json()
    assert version["name"] == "v1"
    assert version["selected_count"] == len(_image_ids(client, project_id)) == 3

    listed = client.get(f"/projects/{project_id}/dataset/versions").json()["versions"]
    assert [v["id"] for v in listed] == [version["id"]]

    deleted = client.delete(f"/projects/{project_id}/dataset/versions/{version['id']}")
    assert deleted.status_code == 200, deleted.text
    assert client.get(f"/projects/{project_id}/dataset/versions").json() == {"versions": []}


def test_dataset_version_sample_size_limits_images(client, dataset_project):
    project_id = dataset_project["id"]
    client.put(f"/projects/{project_id}/dataset/classes", json={"classes": [{"name": "red"}]})
    _label_all(client, project_id, 0)

    version = client.post(
        f"/projects/{project_id}/dataset/versions/classification",
        json={"name": "small", "sample_size": 2, "seed": 1},
    ).json()
    assert version["selected_count"] == 2


def test_dataset_version_requires_labeled_images(client, dataset_project):
    response = client.post(
        f"/projects/{dataset_project['id']}/dataset/versions/classification", json={"name": "empty"}
    )
    assert response.status_code == 400


# --- settings ---------------------------------------------------------------------

def test_updating_one_provider_field_keeps_the_stored_api_key(client):
    """Regression: the provider entry was replaced wholesale, erasing api_key."""
    first = client.put("/settings/llm", json={"providers": {"openai": {"api_key": "sk-test", "enabled": True}}})
    assert first.status_code == 200, first.text

    second = client.put("/settings/llm", json={"providers": {"openai": {"enabled": False}}})
    assert second.status_code == 200, second.text

    openai = client.get("/settings/llm").json()["settings"]["providers"]["openai"]
    assert openai["enabled"] is False
    assert openai["api_key"] == "sk-test"


def test_an_explicit_empty_api_key_still_clears_it(client):
    client.put("/settings/llm", json={"providers": {"openai": {"api_key": "sk-test"}}})
    client.put("/settings/llm", json={"providers": {"openai": {"api_key": ""}}})

    assert client.get("/settings/llm").json()["settings"]["providers"]["openai"]["api_key"] == ""


# --- websocket ----------------------------------------------------------------------

class _FakeSocket:
    def __init__(self, stall=False):
        self.sent = []
        self.stall = stall

    async def send_text(self, text):
        if self.stall:
            await asyncio.sleep(3600)
        self.sent.append(json.loads(text))


def test_websocket_connection_receives_welcome(client):
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["event"] == "engine/online"


async def test_send_to_targets_a_single_client():
    """Regression: the welcome was broadcast to every open socket on each connect."""
    from engine.core.events import ConnectionManager

    manager = ConnectionManager()
    old, new = _FakeSocket(), _FakeSocket()
    manager.active_connections = [old, new]

    await manager.send_to(new, "engine/online", {"ready": True})

    assert old.sent == []
    assert new.sent == [{"event": "engine/online", "data": {"ready": True}}]


async def test_a_stalled_client_cannot_block_broadcasts(monkeypatch):
    """Regression: sends were awaited one by one, so one stuck client stalled every
    broadcaster -- including the training log reader draining the runner's pipe."""
    from engine.core import events

    monkeypatch.setattr(events, "SEND_TIMEOUT_SECONDS", 0.2)
    manager = events.ConnectionManager()
    stuck, healthy = _FakeSocket(stall=True), _FakeSocket()
    manager.active_connections = [stuck, healthy]

    started = time.monotonic()
    await manager.broadcast("train/logs", {"message": "hi"})

    assert time.monotonic() - started < 2
    assert healthy.sent == [{"event": "train/logs", "data": {"message": "hi"}}]
    assert manager.active_connections == [healthy], "the stalled client is dropped"


async def test_broadcast_preserves_order_per_client():
    from engine.core.events import ConnectionManager

    manager = ConnectionManager()
    sockets = [_FakeSocket() for _ in range(3)]
    manager.active_connections = list(sockets)

    for n in range(5):
        await manager.broadcast("train/metrics", {"n": n})

    for socket in sockets:
        assert [m["data"]["n"] for m in socket.sent] == [0, 1, 2, 3, 4]

"""Characterization tests for the projects API.

These lock in *current* behavior so the persistence rework can be proven
behavior-preserving. If a change here forces a test edit, that edit is the
change's real blast radius — not incidental churn.
"""


def test_create_project_returns_generated_id_and_timestamps(client):
    response = client.post("/projects", json={"name": "Widgets", "description": "d"})

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "Widgets"
    assert body["description"] == "d"
    assert len(body["id"]) == 8
    assert body["created_at"] == body["updated_at"]
    assert body["datasets"] == []


def test_create_project_defaults_analysis_type_to_classification(client):
    body = client.post("/projects", json={"name": "NoType"}).json()
    assert body["analysis_type"] == "classification"


def test_create_project_accepts_detection(client):
    body = client.post("/projects", json={"name": "Det", "analysis_type": "detection"}).json()
    assert body["analysis_type"] == "detection"


def test_new_project_reports_zeroed_stats(project):
    for field in ("images_total", "labeled_images", "labels_total", "classes_total",
                  "sources_total", "runs_total"):
        assert project[field] == 0
    assert project["last_run_at"] is None


def test_get_project_roundtrips(client, project):
    fetched = client.get(f"/projects/{project['id']}").json()
    assert fetched["id"] == project["id"]
    assert fetched["name"] == project["name"]


def test_get_unknown_project_is_404(client):
    assert client.get("/projects/does-not-exist").status_code == 404


def test_list_projects_includes_created(client, project):
    listed = client.get("/projects").json()
    assert [item["id"] for item in listed] == [project["id"]]


def test_list_projects_is_empty_before_any_create(client):
    assert client.get("/projects").json() == []


def test_list_projects_sorts_newest_first(client):
    first = client.post("/projects", json={"name": "First"}).json()
    second = client.post("/projects", json={"name": "Second"}).json()

    listed = client.get("/projects").json()
    ids = [item["id"] for item in listed]
    assert set(ids) == {first["id"], second["id"]}
    # Sorted by created_at descending.
    assert ids == sorted(
        ids,
        key=lambda pid: next(p["created_at"] for p in listed if p["id"] == pid),
        reverse=True,
    )


def test_project_cover_is_its_first_image_and_absent_while_empty(client, project, sample_images):
    """The project card shows a dataset image, or a default one for an empty project."""
    assert project["cover_image_id"] is None

    added = client.post(f"/projects/{project['id']}/dataset/ingest/files", json={"paths": sample_images}).json()

    listed = next(entry for entry in client.get("/projects").json() if entry["id"] == project["id"])
    assert listed["cover_image_id"] == added["added"][0]["id"]
    thumbnail = client.get(
        f"/projects/{project['id']}/dataset/images/{listed['cover_image_id']}/thumbnail", params={"size": 512}
    )
    assert thumbnail.status_code == 200
    assert thumbnail.headers["content-type"].startswith("image/")

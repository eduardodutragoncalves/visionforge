import json
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from engine.services import catalog_http


@pytest.mark.parametrize(("provider", "url", "payload", "method"), [
    ("ultralytics", "https://api.ultralytics.com/v1/account/summary", {"username": "example"}, "GET"),
    ("kaggle", "https://api.kaggle.com/v1/api.v1.DiagnosticsService/Hello", {"userName": "example"}, "POST"),
    ("roboflow", "https://api.roboflow.com/", {"workspace": "example"}, "GET"),
])
def test_connection_checks_authenticated_account(client, monkeypatch, provider, url, payload, method):
    def open_account(request, *, timeout):
        assert request.full_url == url
        assert request.get_method() == method
        assert request.get_header("Authorization") == "Bearer candidate-token"
        assert timeout == 10
        if method == "POST":
            assert json.loads(request.data) == {}
            assert request.get_header("Content-type") == "application/json"
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(catalog_http.opener, "open", open_account)
    response = client.post(f"/settings/dataset-catalogs/{provider}/test-connection", json={"api_key": " candidate-token "})
    assert response.status_code == 200
    assert response.json() == {"connected": True}


@pytest.mark.parametrize(("failure", "detail"), [
    (401, "rejected this API token"),
    (403, "does not have access"),
    (429, "limiting requests"),
    ("network", "Could not verify the connection"),
    ("anonymous", "did not confirm an account"),
])
def test_connection_failure_does_not_expose_the_token(client, monkeypatch, failure, detail):
    def open_account(request, *, timeout):
        if failure == "anonymous":
            return BytesIO(b'{"welcome":"Roboflow API"}')
        if failure == "network":
            raise URLError("private-candidate-token")
        raise HTTPError(request.full_url, failure, "private-candidate-token", {}, BytesIO())

    monkeypatch.setattr(catalog_http.opener, "open", open_account)
    response = client.post("/settings/dataset-catalogs/roboflow/test-connection", json={"api_key": "private-candidate-token"})
    assert response.status_code == 400
    assert detail in response.json()["detail"]
    assert "private-candidate-token" not in response.text


def test_empty_connection_token_ignores_environment_key(client, monkeypatch):
    monkeypatch.setenv("ULTRALYTICS_API_KEY", "environment-token")

    def open_account(*_args, **_kwargs):
        pytest.fail("An empty candidate should not use the saved environment token")

    monkeypatch.setattr(catalog_http.opener, "open", open_account)
    response = client.post("/settings/dataset-catalogs/ultralytics/test-connection", json={"api_key": " "})
    assert response.status_code == 400

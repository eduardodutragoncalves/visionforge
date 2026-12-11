"""Runpod API v2 client, against a recorded-shape fake transport (no network)."""

import json

import pytest

from engine.services.runpod_client import POD_PREFIX, RunpodClient, RunpodError


class FakeRunpod:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, headers, json.loads(body) if body else None))
        status, payload = self.responses.pop(0)
        return status, b"" if payload is None else json.dumps(payload).encode()


def client(*responses):
    fake = FakeRunpod(*responses)
    return RunpodClient("rpa_test_key", send=fake), fake


def test_requests_carry_the_key_as_a_bearer_token_and_never_in_the_url():
    runpod, fake = client((200, {"balanceAmount": 12.5, "billingMode": "PREPAID"}))
    assert runpod.balance()["balanceAmount"] == 12.5
    method, url, headers, _ = fake.calls[0]
    assert (method, url) == ("GET", "https://api.runpod.io/v2/billing/balance")
    assert headers["Authorization"] == "Bearer rpa_test_key"
    assert "rpa_test_key" not in url and "rpa_test_key" not in repr(runpod)


@pytest.mark.parametrize("key", ["", "   ", "has space", "quebra\nlinha", "x" * 5000])
def test_unusable_keys_are_rejected_before_any_request(key):
    with pytest.raises(RunpodError, match="Settings"):
        RunpodClient(key, send=FakeRunpod())


def test_failures_explain_what_to_do():
    runpod, _ = client((401, {"title": "Unauthorized", "status": 401, "detail": "bad key"}),
                       (403, {"title": "Forbidden", "status": 403, "detail": "scope"}),
                       (422, {"title": "Unprocessable", "status": 422, "detail": "No machine has this GPU.", "code": "NO_CAPACITY"}))
    with pytest.raises(RunpodError, match="rejected the API key"):
        runpod.account()
    with pytest.raises(RunpodError, match="scopes"):
        runpod.account()
    with pytest.raises(RunpodError, match="No machine has this GPU") as failure:
        runpod.account()
    assert (failure.value.status, failure.value.code) == (422, "NO_CAPACITY")


def test_registering_an_ssh_key_keeps_the_keys_already_on_the_account():
    existing = ["ssh-ed25519 AAAAexisting me@laptop", "ssh-rsa AAAAother work"]
    runpod, fake = client((200, {"keys": existing}), (200, {"keys": []}))
    assert runpod.register_ssh_key("ssh-ed25519   AAAAnew  visionforge\n") is True
    assert fake.calls[1][0] == "PUT"
    assert fake.calls[1][3] == {"keys": [*existing, "ssh-ed25519 AAAAnew visionforge"]}

    # Same key under another comment: nothing is written.
    runpod, fake = client((200, {"keys": existing}))
    assert runpod.register_ssh_key("ssh-ed25519 AAAAexisting renamed") is False
    assert [call[0] for call in fake.calls] == ["GET"]


def test_created_pods_are_named_for_visionforge_and_do_not_restart():
    runpod, fake = client((201, {"id": "pod1", "status": "PROVISIONING"}))
    runpod.create_pod(name="run_ab12", image="runpod/pytorch", gpu_id="NVIDIA GeForce RTX 4090", cloud="COMMUNITY", disk_gb=30)
    body = fake.calls[0][3]
    assert body["name"] == POD_PREFIX + "run_ab12"
    assert body["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1}
    assert body["ports"] == ["22/tcp"] and body["startSsh"] is True
    assert body["restarts"] == {"policy": "NEVER"}
    # No time limit unless the person sets one.
    assert "stopAt" not in body


def test_only_visionforge_pods_that_still_exist_are_listed():
    runpod, fake = client(
        (200, {"pods": [{"id": "a", "name": "visionforge-run_1", "status": "RUNNING"}, {"id": "b", "name": "my-notebook", "status": "RUNNING"}],
               "pagination": {"hasNextPage": True, "nextCursor": "c2"}}),
        (200, {"pods": [{"id": "c", "name": "visionforge-run_2", "status": "TERMINATED"}, {"id": "d", "name": "visionforge-run_3", "status": "EXITED"}],
               "pagination": {"hasNextPage": False}}),
    )
    assert [pod["id"] for pod in runpod.visionforge_pods()] == ["a", "d"]
    assert fake.calls[1][1].endswith("/pods?cursor=c2")


def test_exec_and_terminate():
    runpod, fake = client((200, {"stdout": "ok\n", "stderr": "", "exitCode": 0, "timedOut": False, "truncated": False}),
                          (404, {"title": "Not Found", "status": 404, "detail": "gone"}))
    result = runpod.exec("pod/1", ["sh", "-c", "echo ok"], timeout_seconds=90)
    assert (result.stdout, result.exit_code, result.timed_out) == ("ok\n", 0, False)
    assert fake.calls[0][1].endswith("/pods/pod%2F1/exec") and fake.calls[0][3]["timeoutSeconds"] == 25
    runpod.terminate_pod("pod1")  # Already gone: not an error.

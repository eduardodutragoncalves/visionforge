"""Client for the Runpod REST API v2 (https://api.runpod.io/v2).

Only the calls that automatic training needs. Every pod that VisionForge creates
is named with POD_PREFIX, so pods left behind by an interrupted run can be found.
"""

import json
from dataclasses import dataclass
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASE_URL = "https://api.runpod.io/v2"
POD_PREFIX = "visionforge-"
TIMEOUT_SECONDS = 30
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
# The exec call waits at most 25 seconds for a command (API limit).
EXEC_TIMEOUT_SECONDS = 25
# How the API reports failures that the person can act on.
MESSAGES = {
    401: "Runpod rejected the API key. Create a new key in the Runpod console and save it in Settings.",
    403: "The Runpod API key has no permission for this action. Check the key's scopes in the Runpod console.",
    429: "Runpod is limiting requests from this key. Wait a moment and try again.",
}


class RunpodError(Exception):
    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


class _NoRedirect(HTTPRedirectHandler):
    # The key travels in a header, so it must never follow a redirect to another host.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_opener = build_opener(_NoRedirect())


def _send(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, bytes]:
    request = Request(url, data=body, headers=headers, method=method)
    try:
        with _opener.open(request, timeout=timeout) as response:
            return response.status, response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        return error.code, error.read(MAX_RESPONSE_BYTES + 1)
    except (URLError, TimeoutError, OSError) as error:
        raise RunpodError(f"Could not reach Runpod: {getattr(error, 'reason', error)}") from error


Sender = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    truncated: bool


class RunpodClient:
    def __init__(self, api_key: str, *, send: Sender = _send, base_url: str = BASE_URL):
        key = (api_key or "").strip()
        if not key or len(key) > 4096 or not all("!" <= char <= "~" for char in key):
            raise RunpodError("Save a Runpod API key in Settings first.")
        self._key = key
        self._send = send
        self._base_url = base_url.rstrip("/")

    def __repr__(self) -> str:
        return "RunpodClient(api_key=***)"

    def _call(self, method: str, path: str, *, query: dict | None = None, body: dict | None = None,
              timeout: float = TIMEOUT_SECONDS) -> Any:
        url = self._base_url + path
        if query:
            url += "?" + urlencode({name: value for name, value in query.items() if value is not None})
        headers = {"Authorization": f"Bearer {self._key}", "Accept": "application/json", "User-Agent": "VisionForge"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        status, raw = self._send(method, url, headers, data, timeout)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise RunpodError("Runpod returned an unexpectedly large response.", status)
        try:
            payload = json.loads(raw) if raw.strip() else None
        except ValueError:
            payload = None
        if 200 <= status < 300:
            return payload
        problem = payload if isinstance(payload, dict) else {}
        detail = str(problem.get("detail") or problem.get("title") or f"HTTP {status}")
        raise RunpodError(MESSAGES.get(status) or f"Runpod: {detail}", status, problem.get("code"))

    # Account ---------------------------------------------------------------

    def account(self) -> dict:
        return self._call("GET", "/account")

    def balance(self) -> dict:
        """Return `balanceAmount` (USD) and `billingMode` (PREPAID or POSTPAID)."""
        return self._call("GET", "/billing/balance")

    def ssh_keys(self) -> list[str]:
        return list((self._call("GET", "/account/ssh-keys") or {}).get("keys") or [])

    def register_ssh_key(self, public_key: str) -> bool:
        """Add one public key to the account. Return False when it was already registered.

        The API replaces the whole list on every write, so the current keys are
        read first and sent back with the new one.
        """
        entry = " ".join(public_key.split())
        material = entry.split(" ")[:2]
        if len(material) != 2:
            raise RunpodError("The SSH public key is not valid.")
        current = self.ssh_keys()
        if any(key.split()[:2] == material for key in current):
            return False
        self._call("PUT", "/account/ssh-keys", body={"keys": [*current, entry]})
        return True

    # Catalog ---------------------------------------------------------------

    def gpus(self, *, cloud: str | None = None, count: int = 1, min_cuda_version: str | None = None) -> list[dict]:
        """GPU types with price per hour and current pod availability."""
        payload = self._call("GET", "/catalog/gpus", query={
            "include": "AVAILABILITY", "product": "POD", "count": count, "cloud": cloud,
            "minCudaVersion": min_cuda_version,
        })
        return list((payload or {}).get("gpus") or [])

    # Pods ------------------------------------------------------------------

    def create_pod(self, *, name: str, image: str, gpu_id: str, gpu_count: int = 1, cloud: str = "SECURE",
                   disk_gb: int = 50, data_center_ids: list[str] | None = None, env: dict[str, str] | None = None,
                   stop_at: str | None = None, min_cuda_version: str | None = None) -> dict:
        """Create a GPU pod with SSH on a public port. `stop_at` is an RFC 3339 time, or None for no limit."""
        body: dict[str, Any] = {
            "name": name if name.startswith(POD_PREFIX) else POD_PREFIX + name,
            "image": image,
            "gpu": {"id": gpu_id, "count": gpu_count},
            "cloud": cloud,
            "disk": disk_gb,
            "ports": ["22/tcp"],
            "startSsh": True,
            # A crashed container must not restart and train again on its own.
            "restarts": {"policy": "NEVER"},
        }
        if min_cuda_version:
            body["gpu"]["minCudaVersion"] = min_cuda_version
        if data_center_ids:
            body["dataCenterIds"] = data_center_ids
        if env:
            body["env"] = env
        if stop_at:
            body["stopAt"] = stop_at
        return self._call("POST", "/pods", body=body, timeout=60)

    def pod(self, pod_id: str) -> dict:
        return self._call("GET", f"/pods/{quote(pod_id, safe='')}")

    def visionforge_pods(self) -> list[dict]:
        """Pods on the account that VisionForge created and that still exist."""
        found, cursor = [], None
        for _ in range(20):
            payload = self._call("GET", "/pods", query={"cursor": cursor}) or {}
            found += [pod for pod in payload.get("pods") or [] if str(pod.get("name", "")).startswith(POD_PREFIX)]
            pagination = payload.get("pagination") or {}
            cursor = pagination.get("nextCursor")
            if not pagination.get("hasNextPage") or not cursor:
                break
        return [pod for pod in found if pod.get("status") != "TERMINATED"]

    def exec(self, pod_id: str, command: list[str], *, timeout_seconds: int = 20) -> ExecResult:
        """Run one command in the pod. It needs no SSH; long work must be started detached."""
        wait = max(1, min(EXEC_TIMEOUT_SECONDS, timeout_seconds))
        payload = self._call("POST", f"/pods/{quote(pod_id, safe='')}/exec",
                             body={"command": command, "timeoutSeconds": wait}, timeout=wait + 20) or {}
        return ExecResult(
            stdout=str(payload.get("stdout") or ""), stderr=str(payload.get("stderr") or ""),
            exit_code=payload.get("exitCode"), timed_out=bool(payload.get("timedOut")),
            truncated=bool(payload.get("truncated")),
        )

    def stop_pod(self, pod_id: str) -> None:
        self._call("POST", f"/pods/{quote(pod_id, safe='')}/action", body={"action": "stop"})

    def terminate_pod(self, pod_id: str) -> None:
        """Delete the pod and its disks. A pod that is already gone counts as terminated."""
        try:
            self._call("DELETE", f"/pods/{quote(pod_id, safe='')}")
        except RunpodError as error:
            if error.status != 404:
                raise

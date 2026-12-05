"""HTTP helpers for catalog metadata and signed artifacts."""

import json
import os
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from engine.services.dataset_detection_formats import MAX_METADATA_BYTES, read_limited

NETWORK_TIMEOUT = 30
PROVIDER_NAMES = {"ultralytics": "Ultralytics", "kaggle": "Kaggle", "roboflow": "Roboflow"}

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


opener = build_opener(NoRedirect())


def _provider_headers(provider: str, api_key: str | None, accept: str = "application/json") -> dict[str, str]:
    name = {"ultralytics": "ULTRALYTICS_API_KEY", "kaggle": "KAGGLE_API_TOKEN", "roboflow": "ROBOFLOW_API_KEY"}[provider]
    token = (api_key or os.environ.get(name) or "").strip()
    headers = {"User-Agent": "VisionForge", "Accept": accept}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _open_download(url: str):
    for _ in range(4):
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        signed_host = host in {"cdn.ul.run", "storage.googleapis.com", "app.roboflow.com", "storage.roboflow.com", "weights.roboflow.com"} or host.endswith(".storage.googleapis.com")
        if parsed.scheme != "https" or not signed_host or parsed.username or parsed.password or parsed.port not in (None, 443):
            raise ValueError("The dataset contains an unsupported download URL. Download the artifact manually and import it from your computer.")
        try:
            return opener.open(Request(url, headers={"User-Agent": "VisionForge"}), timeout=NETWORK_TIMEOUT)
        except HTTPError as error:
            location = error.headers.get("Location")
            if error.code not in (301, 302, 303, 307, 308) or not location:
                raise
            url = urljoin(url, location)
            error.close()
    raise ValueError("The dataset download redirected too many times.")


def _read_json_response(response):
    return json.loads(read_limited(response, MAX_METADATA_BYTES))


def _provider_error(provider: str, error: Exception) -> ValueError:
    brand = PROVIDER_NAMES[provider]
    if isinstance(error, HTTPError) and error.code in (401, 403):
        return ValueError(f"{brand} denied access. Check your access on {brand} and save a valid token in Settings → Dataset catalogs, or download the file manually.")
    if isinstance(error, HTTPError) and error.code == 429:
        return ValueError(f"{brand} is limiting requests. Try again shortly.")
    return ValueError(f"Could not reach {brand} for this request. Open the dataset on {brand} to download it manually.")

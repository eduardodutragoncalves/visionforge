"""Runpod settings, the API key held in memory, and the SSH key used to move files.

The API key is write-only: the desktop app encrypts it with the operating
system's credential store and the database keeps only that ciphertext. The
engine receives the plain key in memory while the app is open, and no call
returns it. To change it, the person saves a new one.
"""

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from engine.db import connection
from engine.io import paths

SECRET_NAME = "runpod_api_key"
SETTINGS_NAME = "runpod"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULTS = {
    "cloud": "SECURE",
    "gpu_id": "",
    "gpu_count": 1,
    "image": DEFAULT_IMAGE,
    "data_center_ids": [],
    # None: the training has no time limit.
    "max_hours": None,
    # After training ends, how long the pod waits for VisionForge to fetch the results before it stops itself.
    "download_grace_hours": 12,
    "ssh_mode": "auto",
    "ssh_private_key_path": "",
}

_api_key: str | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hint(api_key: str) -> str:
    return api_key[-4:]


def _secret_row() -> dict | None:
    conn = connection.connect()
    try:
        row = conn.execute("SELECT ciphertext, hint, updated_at FROM app_secrets WHERE name = ?", (SECRET_NAME,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def key_status(include_ciphertext: bool = False) -> dict:
    """What can be shown about the key. The ciphertext is only for the desktop app, which can decrypt it."""
    row = _secret_row()
    status = {
        "configured": row is not None,
        "unlocked": row is not None and _api_key is not None,
        "hint": row["hint"] if row else None,
        "updated_at": row["updated_at"] if row else None,
    }
    if include_ciphertext:
        status["ciphertext"] = row["ciphertext"] if row else None
    return status


def save_key(api_key: str, ciphertext: str) -> dict:
    global _api_key
    key = api_key.strip()
    if not key or not ciphertext.strip():
        raise ValueError("The Runpod API key and its encrypted form are both required.")
    conn = connection.connect()
    try:
        with connection.transaction(conn):
            conn.execute(
                "INSERT INTO app_secrets (name, ciphertext, hint, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET ciphertext = excluded.ciphertext, hint = excluded.hint, "
                "updated_at = excluded.updated_at",
                (SECRET_NAME, ciphertext.strip(), _hint(key), _now()),
            )
    finally:
        conn.close()
    _api_key = key
    return key_status()


def unlock(api_key: str) -> dict:
    """Receive the key that the desktop app decrypted. It must be the one that was saved."""
    global _api_key
    row = _secret_row()
    key = api_key.strip()
    if row is None or not key or _hint(key) != row["hint"]:
        raise ValueError("This is not the Runpod API key that was saved.")
    _api_key = key
    return key_status()


def remove_key() -> dict:
    global _api_key
    conn = connection.connect()
    try:
        with connection.transaction(conn):
            conn.execute("DELETE FROM app_secrets WHERE name = ?", (SECRET_NAME,))
    finally:
        conn.close()
    _api_key = None
    return key_status()


def api_key() -> str:
    """The key for a Runpod call. Raises with what the person has to do when it is not available."""
    if _api_key:
        return _api_key
    if _secret_row() is None:
        raise ValueError("Save a Runpod API key in Settings first.")
    raise ValueError("The Runpod API key is locked. Open the VisionForge desktop app to unlock it.")


def load_settings() -> dict:
    conn = connection.connect()
    try:
        row = conn.execute("SELECT value_json FROM app_settings WHERE key = ?", (SETTINGS_NAME,)).fetchone()
    finally:
        conn.close()
    try:
        stored = json.loads(row["value_json"]) if row else {}
    except ValueError:
        stored = {}
    return {**DEFAULTS, **{name: value for name, value in stored.items() if name in DEFAULTS}}


def save_settings(changes: dict) -> dict:
    settings = {**load_settings(), **{name: value for name, value in changes.items() if name in DEFAULTS}}
    if settings["cloud"] not in {"SECURE", "COMMUNITY"}:
        raise ValueError("Choose Secure Cloud or Community Cloud.")
    if settings["ssh_mode"] not in {"auto", "manual"}:
        raise ValueError("Choose how the SSH key is provided.")
    if type(settings["gpu_count"]) is not int or not 1 <= settings["gpu_count"] <= 8:
        raise ValueError("The number of GPUs must be from 1 to 8.")
    for name, allow_none in (("max_hours", True), ("download_grace_hours", False)):
        value = settings[name]
        if value is None and allow_none:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 24 * 30:
            raise ValueError("Time limits are a number of hours greater than zero.")
    if not str(settings["image"]).strip():
        settings["image"] = DEFAULT_IMAGE
    conn = connection.connect()
    try:
        with connection.transaction(conn):
            conn.execute(
                "INSERT INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
                (SETTINGS_NAME, json.dumps(settings), _now()),
            )
    finally:
        conn.close()
    return settings


# SSH key ---------------------------------------------------------------------

def _generated_key_path() -> Path:
    return paths.get_settings_dir() / "runpod" / "id_ed25519"


def ssh_private_key_path(settings: dict | None = None) -> Path:
    settings = settings or load_settings()
    if settings["ssh_mode"] == "manual":
        return Path(str(settings["ssh_private_key_path"] or "")).expanduser()
    return _generated_key_path()


def ssh_public_key(settings: dict | None = None) -> str | None:
    """The public half of the key that VisionForge uses, or None when there is no usable key yet."""
    private = ssh_private_key_path(settings)
    if not str(private) or not private.is_file():
        return None
    public = Path(str(private) + ".pub")
    if public.is_file():
        return " ".join(public.read_text(encoding="utf-8").split())
    keygen = shutil.which("ssh-keygen")
    if not keygen:
        return None
    derived = subprocess.run([keygen, "-y", "-f", str(private)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return " ".join(derived.stdout.split()) if derived.returncode == 0 and derived.stdout.strip() else None


def ensure_generated_ssh_key() -> str:
    """Create VisionForge's own key pair once and return the public key."""
    private = _generated_key_path()
    if not private.is_file():
        keygen = shutil.which("ssh-keygen")
        if not keygen:
            raise ValueError("ssh-keygen was not found. Install the OpenSSH client to let VisionForge create its key.")
        private.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        created = subprocess.run(
            [keygen, "-q", "-t", "ed25519", "-N", "", "-C", "visionforge", "-f", str(private)],
            capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        if created.returncode != 0:
            raise ValueError("Could not create the SSH key: " + (created.stderr.strip() or "ssh-keygen failed."))
    public = ssh_public_key({**DEFAULTS, "ssh_mode": "auto"})
    if not public:
        raise ValueError("The SSH key exists but its public half could not be read.")
    return public

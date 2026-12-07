import os
from pathlib import Path

def _resolve_workspace_root() -> Path:
    env_value = os.environ.get("VISIONFORGE_WORKSPACE")
    if env_value:
        return Path(env_value).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]
    return (repo_root / "workspace").resolve()

# Base workspace path (deterministic, not tied to current working directory)
WORKSPACE_ROOT = _resolve_workspace_root()

def get_workspace_root() -> Path:
    return WORKSPACE_ROOT

def get_projects_root() -> Path:
    return get_workspace_root() / "projects"

def get_settings_dir() -> Path:
    return get_workspace_root() / "settings"

def get_llm_settings_path() -> Path:
    return get_settings_dir() / "llm_settings.json"

class InvalidPathSegmentError(ValueError):
    """An id that would escape its parent directory when joined into a path."""


def _safe_segment(value: str, kind: str) -> str:
    """Reject ids that are not a single, plain path component.

    Ids arrive straight from URL path parameters. Without this, an id of ".."
    resolved `get_run_dir(pid, "..")` to the project directory itself, and
    `DELETE /projects/{pid}/runs/%2E%2E` then rmtree'd the whole project.
    """
    text = str(value) if value is not None else ""
    if (
        not text
        or text in (".", "..")
        or "/" in text
        or "\\" in text
        or "\x00" in text
    ):
        raise InvalidPathSegmentError(f"Invalid {kind}: {value!r}")
    return text


def get_project_dir(project_id: str) -> Path:
    return get_projects_root() / _safe_segment(project_id, "project id")

def get_project_dataset_dir(project_id: str) -> Path:
    return get_project_dir(project_id) / "dataset"

def get_project_dataset_images_dir(project_id: str) -> Path:
    return get_project_dataset_dir(project_id) / "images"

def get_project_dataset_frames_dir(project_id: str) -> Path:
    return get_project_dataset_dir(project_id) / "frames"

def get_project_inference_dir(project_id: str) -> Path:
    return get_project_dir(project_id) / "inference"

def get_project_inference_images_dir(project_id: str) -> Path:
    return get_project_inference_dir(project_id) / "images"

def get_project_inference_history_path(project_id: str) -> Path:
    return get_project_inference_dir(project_id) / "history.json"

def get_runs_dir(project_id: str) -> Path:
    return get_project_dir(project_id) / "runs"

def get_run_dir(project_id: str, run_id: str) -> Path:
    return get_runs_dir(project_id) / _safe_segment(run_id, "run id")

def get_variants_dir(project_id: str) -> Path:
    return get_project_dir(project_id) / "variants"

def get_variant_dir(project_id: str, variant_id: str) -> Path:
    return get_variants_dir(project_id) / _safe_segment(variant_id, "variant id")

def get_dataset_manifest_path(project_id: str) -> Path:
    return get_project_dir(project_id) / "dataset.json"

def get_dataset_autolabel_manifest_path(project_id: str) -> Path:
    return get_project_dir(project_id) / "dataset_autolabel.json"

def get_models_dir() -> Path:
    """Local cache for models downloaded on demand (never committed)."""
    return get_workspace_root() / "models"

def get_autolabel_models_dir() -> Path:
    return get_models_dir() / "autolabel"

def get_dataset_versions_manifest_path(project_id: str) -> Path:
    return get_project_dir(project_id) / "dataset_versions.json"

def ensure_dirs(path: Path):
    path.mkdir(parents=True, exist_ok=True)

import asyncio
from fastapi import APIRouter, HTTPException, BackgroundTasks, Query
from fastapi.responses import FileResponse
import mimetypes
from pathlib import Path
from pydantic import BaseModel, Field, SecretStr
from typing import Annotated, List, Optional, Literal

from engine.services.dataset_service import dataset_service
from engine.services.dataset_compatibility import check_project_compatibility
from engine.services.dataset_autolabel_service import dataset_autolabel_service
from engine.services.dataset_autolabel_detection_service import dataset_autolabel_detection_service
from engine.services.dataset_labeled_import_service import dataset_labeled_import_service
from engine.services.dataset_version_service import dataset_version_service
from engine.io import manifests, paths
from engine.core.tasks import spawn

router = APIRouter()
PRECLASSIFY_ENABLED = False

class ImportDatasetRequest(BaseModel):
    path: str

class DatasetCatalogSearchRequest(BaseModel):
    provider: Literal["ultralytics", "kaggle", "roboflow"]
    # Theme (e.g. "football"); may be empty when `classes` is given.
    query: str = Field(default="", max_length=200)
    # Wanted class names; results are ranked by how many of them a dataset has.
    classes: List[Annotated[str, Field(max_length=80)]] = Field(default_factory=list, max_length=20)
    page: int = Field(default=1, ge=1)
    api_key: Optional[SecretStr] = None

class DatasetCatalogDownloadRequest(BaseModel):
    provider: Literal["ultralytics", "kaggle", "roboflow"]
    owner: str
    slug: str
    version: int | None = Field(default=None, ge=1)
    api_key: Optional[SecretStr] = None

class LabeledDatasetImportRequest(BaseModel):
    path: str
    signature: str
    class_mapping: dict[int, Optional[str]]
    request_id: str | None = Field(default=None, min_length=1, max_length=64)

class ScanDatasetRequest(BaseModel):
    path: str

class DatasetConfigRequest(BaseModel):
    task: Optional[str] = None
    format: Optional[str] = None

class DatasetClassInput(BaseModel):
    id: Optional[int] = None
    name: str
    color: Optional[str] = None

class UpdateClassesRequest(BaseModel):
    classes: List[DatasetClassInput]

class UpdateClassColorRequest(BaseModel):
    color: str

class ExistingClassReference(BaseModel):
    id: int
    name: str

class CreateDatasetClassRequest(BaseModel):
    name: str
    source_ids: list[int] = Field(default_factory=list)
    expected_classes: list[ExistingClassReference]

class RenameDatasetClassRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    expected_classes: list[ExistingClassReference]

class ReplaceWithModelClassesRequest(BaseModel):
    engine: Literal["yolo", "football", "project"]
    model_size: str
    expected_classes: List[ExistingClassReference]
    class_names: Optional[List[str]] = None

class UpdateLabelsRequest(BaseModel):
    labels: List[int]

class BatchUpdateLabelsRequest(BaseModel):
    image_ids: List[str]
    labels: List[int]

class BoundingBox(BaseModel):
    class_id: int
    x: float
    y: float
    w: float
    h: float

class UpdateBoxesRequest(BaseModel):
    boxes: List[BoundingBox]

class UpdateImageStatusRequest(BaseModel):
    detection_done: Optional[bool] = None

class IngestDirectoriesRequest(BaseModel):
    paths: List[str]
    frame_interval: int = 30

class IngestFilesRequest(BaseModel):
    paths: List[str]

class IngestVideoRequest(BaseModel):
    path: str
    frame_interval: int
    max_frames: Optional[int] = None

class IngestVideosRequest(BaseModel):
    paths: List[str]
    frame_interval: int = 30
    max_frames: Optional[int] = None

class DeleteImagesRequest(BaseModel):
    image_ids: List[str]

class PreclassifyRequest(BaseModel):
    image_ids: List[str]
    model: Optional[str] = "yolov8n-cls.pt"
    topk: Optional[int] = 3

class ClassificationAugmentationRequest(BaseModel):
    request_id: Optional[str] = None
    image_ids: List[str] = Field(default_factory=list)
    target_scope: Literal["all", "labeled", "unlabeled"] = "all"
    copies_per_image: int = 1
    output_size: int = 640
    apply_percent: float = 100.0
    horizontal_flip_percent: float = 50.0
    vertical_flip_percent: float = 0.0
    hsv_h_percent: float = 1.5
    hsv_s_percent: float = 40.0
    hsv_v_percent: float = 40.0
    erasing_percent: float = 0.0
    auto_augment: Optional[str] = None
    force_color_jitter: bool = False


class AutoLabelRunRequest(BaseModel):
    variant_id: str
    image_ids: List[str] = Field(default_factory=list)
    only_unlabeled: bool = True
    min_confidence: float = 0.0


class AutoLabelApplyRequest(BaseModel):
    variant_id: str
    image_ids: List[str] = Field(default_factory=list)
    action: Literal["accept", "reject", "clear"] = "accept"


class DetectionAutoLabelRunRequest(BaseModel):
    model_size: str = "nano"
    engine: str = "yolo"
    image_ids: List[str] = Field(default_factory=list)
    only_unlabeled: bool = True
    min_confidence: float = 0.7
    iou: float = 0.45
    class_names: Optional[List[str]] = None


class DetectionAutoLabelDownloadRequest(BaseModel):
    model_size: str = "nano"
    engine: str = "yolo"


class DetectionAutoLabelApplyRequest(BaseModel):
    model_size: str = "nano"
    engine: str = "yolo"
    image_ids: List[str] = Field(default_factory=list)
    action: Literal["accept", "reject", "clear"] = "accept"
    # When set, only this box of the image's suggestion is accepted
    # (used when the user clicks a single dashed box on the canvas).
    box_index: Optional[int] = None
    override_class_id: Optional[int] = None
    expected_suggestion_updated_at: Optional[str] = None
    class_names: Optional[List[str]] = None


class DetectionReviewRequest(BaseModel):
    model_size: str = "nano"
    engine: str = "yolo"
    class_names: Optional[List[str]] = None
    include_suggestions: bool = True
    expected_suggestion_updated_at: Optional[str] = None


class CreateClassificationDatasetVersionRequest(BaseModel):
    name: Optional[str] = None
    sample_size: Optional[int] = None
    balance_classes: bool = False
    orientation: Literal["any", "landscape", "portrait", "square"] = "any"
    resolution: Literal["any", "hd", "fhd", "qhd", "uhd"] = "any"
    seed: Optional[int] = None

@router.get("/projects/{project_id}/dataset")
async def get_dataset(project_id: str):
    # Checked here rather than in the service: the service lazily creates a dataset
    # on first access, so a GET for an unknown id used to insert rows for it.
    if not manifests.manifest_exists(paths.get_project_dir(project_id) / "project.json"):
        raise HTTPException(status_code=404, detail=f"Project {project_id} not found")
    try:
        return dataset_service.get_dataset(project_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/projects/{project_id}/dataset/images")
async def list_images(project_id: str, limit: int = 200, offset: int = 0):
    try:
        return dataset_service.list_images(project_id, limit=limit, offset=offset)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/projects/{project_id}/dataset/images/{image_id}/file")
@router.head("/projects/{project_id}/dataset/images/{image_id}/file", include_in_schema=False)
async def get_image_file(project_id: str, image_id: str):
    try:
        image_path = dataset_service.get_image_path(project_id, image_id)
        file_path = Path(image_path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Image not found on disk")
        dataset_dir = paths.get_project_dataset_dir(project_id).resolve()
        resolved_path = file_path.resolve()
        if not resolved_path.is_relative_to(dataset_dir):
            raise HTTPException(status_code=403, detail="Image path not allowed")
        media_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        return FileResponse(str(file_path), media_type=media_type, filename=file_path.name)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/projects/{project_id}/dataset/images/{image_id}/thumbnail")
async def get_image_thumbnail(project_id: str, image_id: str, size: int = 256):
    try:
        thumbnail_path = await asyncio.to_thread(
            dataset_service.get_or_create_thumbnail_path,
            project_id,
            image_id,
            size
        )
        return FileResponse(
            str(thumbnail_path),
            media_type="image/jpeg",
            filename=thumbnail_path.name,
            headers={"Cache-Control": "public, max-age=86400"}
        )
    except HTTPException:
        raise
    except Exception as e:
        message = str(e)
        if "not found" in message.lower():
            raise HTTPException(status_code=404, detail=message)
        if "not allowed" in message.lower():
            raise HTTPException(status_code=403, detail=message)
        raise HTTPException(status_code=400, detail=message)

@router.delete("/projects/{project_id}/dataset/images/{image_id}")
async def delete_image(project_id: str, image_id: str):
    try:
        return dataset_service.delete_image(project_id, image_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/images/delete")
async def delete_images(project_id: str, request: DeleteImagesRequest):
    try:
        return dataset_service.delete_images(project_id, request.image_ids)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.put("/projects/{project_id}/dataset")
async def update_dataset_config(project_id: str, request: DatasetConfigRequest):
    try:
        return dataset_service.update_dataset_config(project_id, request.dict(exclude_none=True))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.put("/projects/{project_id}/dataset/classes")
async def update_dataset_classes(project_id: str, request: UpdateClassesRequest):
    try:
        payload = [cls.dict(exclude_none=True) for cls in request.classes]
        return dataset_service.update_classes(project_id, payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.patch("/projects/{project_id}/dataset/classes/{class_id}/color")
async def update_dataset_class_color(project_id: str, class_id: int, request: UpdateClassColorRequest):
    try:
        return dataset_service.update_class_color(project_id, class_id, request.color)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/projects/{project_id}/dataset/classes")
async def create_dataset_class(project_id: str, request: CreateDatasetClassRequest):
    try:
        return dataset_service.create_dataset_class(
            project_id, request.name, request.source_ids,
            [{"id": entry.id, "name": entry.name} for entry in request.expected_classes],
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/projects/{project_id}/dataset/classes/{class_id}/rename")
async def rename_dataset_class(project_id: str, class_id: int, request: RenameDatasetClassRequest):
    """Rename a class; if the name is taken, merge into that class. Annotations follow."""
    try:
        return await asyncio.to_thread(
            dataset_service.rename_class, project_id, class_id, request.name,
            [{"id": entry.id, "name": entry.name} for entry in request.expected_classes],
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.get("/projects/{project_id}/dataset/compatibility")
async def get_dataset_training_compatibility(project_id: str, version_id: str | None = None):
    """Whether the dataset can be trained with the models offered today, and why not."""
    try:
        return await asyncio.to_thread(check_project_compatibility, project_id, version_id)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/projects/{project_id}/dataset/classes/use-model")
async def use_detection_model_classes(project_id: str, request: ReplaceWithModelClassesRequest):
    try:
        model = next((
            entry for entry in dataset_autolabel_detection_service.list_models(project_id)
            if entry["engine"] == request.engine and entry["id"] == request.model_size
        ), None)
        if not model or not model.get("classes"):
            raise ValueError("This model does not have a verified class list.")
        selected = dataset_autolabel_detection_service.select_model_classes(model["classes"], request.class_names)
        return dataset_service.replace_detection_model_classes(
            project_id, selected,
            [{"id": cls.id, "name": cls.name} for cls in request.expected_classes],
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.put("/projects/{project_id}/dataset/images/{image_id}/labels")
async def update_image_labels(project_id: str, image_id: str, request: UpdateLabelsRequest):
    try:
        return dataset_service.update_image_labels(project_id, image_id, request.labels)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.put("/projects/{project_id}/dataset/images/labels")
async def update_images_labels(project_id: str, request: BatchUpdateLabelsRequest):
    try:
        return dataset_service.update_images_labels(project_id, request.image_ids, request.labels)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.put("/projects/{project_id}/dataset/images/{image_id}/boxes")
async def update_image_boxes(project_id: str, image_id: str, request: UpdateBoxesRequest):
    try:
        payload = [box.dict() for box in request.boxes]
        return dataset_service.update_image_boxes(project_id, image_id, payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.put("/projects/{project_id}/dataset/images/{image_id}/status")
async def update_image_status(project_id: str, image_id: str, request: UpdateImageStatusRequest):
    if request.detection_done is None:
        raise HTTPException(status_code=400, detail="No status field provided")
    try:
        return dataset_service.update_image_detection_status(
            project_id,
            image_id,
            request.detection_done
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.put("/projects/{project_id}/dataset/images/{image_id}/review")
async def save_detection_review(project_id: str, image_id: str, request: DetectionReviewRequest):
    try:
        return await dataset_autolabel_detection_service.save_image_review(
            project_id, image_id, request.model_size, engine=request.engine,
            class_names=request.class_names, include_suggestions=request.include_suggestions,
            expected_suggestion_updated_at=request.expected_suggestion_updated_at,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/projects/{project_id}/dataset/ingest/directories")
async def ingest_directories(project_id: str, request: IngestDirectoriesRequest):
    try:
        return await dataset_service.ingest_directories(project_id, request.paths, request.frame_interval)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/ingest/files")
async def ingest_files(project_id: str, request: IngestFilesRequest):
    try:
        return await dataset_service.ingest_files(project_id, request.paths)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/ingest/video")
async def ingest_video(project_id: str, request: IngestVideoRequest):
    try:
        return await dataset_service.ingest_video(project_id, request.path, request.frame_interval, request.max_frames)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/ingest/videos")
async def ingest_videos(project_id: str, request: IngestVideosRequest):
    try:
        return await dataset_service.ingest_videos(project_id, request.paths, request.frame_interval, request.max_frames)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/labeled-import/search")
async def search_labeled_datasets(project_id: str, request: DatasetCatalogSearchRequest):
    try:
        secret = request.api_key.get_secret_value() if request.api_key else None
        task = dataset_service.get_dataset(project_id)["task"]
        return await asyncio.to_thread(
            dataset_labeled_import_service.search, request.provider, request.query, secret, request.page, task,
            request.classes,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/projects/{project_id}/dataset/labeled-import/download")
async def download_labeled_dataset(project_id: str, request: DatasetCatalogDownloadRequest):
    try:
        secret = request.api_key.get_secret_value() if request.api_key else None
        task = dataset_service.get_dataset(project_id)["task"]
        return await asyncio.to_thread(
            dataset_labeled_import_service.download, project_id, request.provider, request.owner, request.slug, secret,
            task, request.version,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/projects/{project_id}/dataset/labeled-import/preview")
async def preview_labeled_dataset(project_id: str, request: ImportDatasetRequest):
    try:
        task = dataset_service.get_dataset(project_id)["task"]
        return await asyncio.to_thread(dataset_labeled_import_service.preview, request.path, task)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/projects/{project_id}/dataset/labeled-import")
async def import_labeled_dataset(project_id: str, request: LabeledDatasetImportRequest):
    try:
        return await dataset_labeled_import_service.import_file(
            project_id, request.path, request.signature, request.class_mapping, request.request_id,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/projects/{project_id}/dataset/validate")
async def validate_dataset(project_id: str, request_id: Annotated[str | None, Query(max_length=64)] = None):
    try:
        return await dataset_service.validate_current_dataset(project_id, request_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/preclassify")
async def preclassify_dataset(project_id: str, request: PreclassifyRequest):
    if not PRECLASSIFY_ENABLED:
        raise HTTPException(status_code=503, detail="Pre-classification is temporarily disabled.")
    try:
        from engine.services.preclassify_service import preclassify_service
        dataset = dataset_service.get_dataset(project_id)
        images = dataset.get("images", [])
        by_id = {img.get("id"): img.get("path") for img in images}
        targets = [
            (image_id, by_id[image_id])
            for image_id in request.image_ids
            if image_id in by_id
        ]
        results = preclassify_service.preclassify_images(
            targets,
            request.model or "yolov8n-cls.pt",
            request.topk or 3
        )
        return {"model": request.model, "results": results}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/augment/classification")
async def augment_classification_dataset(project_id: str, request: ClassificationAugmentationRequest):
    try:
        return await dataset_service.augment_classification_images(
            project_id,
            request.image_ids,
            request.dict(exclude_none=True)
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/projects/{project_id}/dataset/autolabel/classification/models")
async def list_autolabel_classification_models(project_id: str):
    try:
        models = dataset_autolabel_service.list_classification_models(project_id)
        return {"models": models}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/projects/{project_id}/dataset/autolabel/classification/run")
async def run_autolabel_classification(project_id: str, request: AutoLabelRunRequest):
    try:
        return await dataset_autolabel_service.run_classification_suggestions(
            project_id=project_id,
            variant_id=request.variant_id,
            image_ids=request.image_ids,
            only_unlabeled=request.only_unlabeled,
            min_confidence=request.min_confidence,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/projects/{project_id}/dataset/autolabel/classification/suggestions")
async def list_autolabel_classification_suggestions(
    project_id: str,
    variant_id: str,
    status: Optional[str] = "pending",
    only_unlabeled: bool = True
):
    try:
        suggestions = await dataset_autolabel_service.get_classification_suggestions_map(
            project_id=project_id,
            variant_id=variant_id,
            status=status,
            only_unlabeled=only_unlabeled,
        )
        return {
            "project_id": project_id,
            "variant_id": variant_id,
            "status": status,
            "only_unlabeled": only_unlabeled,
            "count": len(suggestions),
            "suggestions": suggestions,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/projects/{project_id}/dataset/autolabel/classification/apply")
async def apply_autolabel_classification(project_id: str, request: AutoLabelApplyRequest):
    try:
        return await dataset_autolabel_service.apply_classification_suggestions(
            project_id=project_id,
            variant_id=request.variant_id,
            image_ids=request.image_ids,
            action=request.action,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/projects/{project_id}/dataset/autolabel/detection/models")
async def list_autolabel_detection_models(project_id: str):
    try:
        models = await asyncio.to_thread(dataset_autolabel_detection_service.list_models, project_id)
        device = dataset_autolabel_detection_service.get_device_info()
        return {"models": models, "device": device}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/projects/{project_id}/dataset/autolabel/detection/download")
async def download_autolabel_detection_model(project_id: str, request: DetectionAutoLabelDownloadRequest):
    """Download a pre-annotation model on demand (triggered when the user picks it).

    YOLO sizes come from the Ultralytics assets release; the football
    detector downloads its .pt from Hugging Face (FOOTBALL_MODEL_URL).
    """
    try:
        result = await asyncio.to_thread(
            dataset_autolabel_detection_service.ensure_model_downloaded,
            request.model_size,
            request.engine,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/projects/{project_id}/dataset/autolabel/detection/run")
async def run_autolabel_detection(project_id: str, request: DetectionAutoLabelRunRequest):
    try:
        return await dataset_autolabel_detection_service.run_detection_suggestions(
            project_id=project_id,
            model_size=request.model_size,
            image_ids=request.image_ids,
            only_unlabeled=request.only_unlabeled,
            min_confidence=request.min_confidence,
            iou=request.iou,
            engine=request.engine,
            class_names=request.class_names,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/projects/{project_id}/dataset/autolabel/detection/suggestions")
async def list_autolabel_detection_suggestions(
    project_id: str,
    model_size: str = "nano",
    engine: str = "yolo",
    status: Optional[str] = "pending",
    only_unlabeled: bool = True,
    class_names: Annotated[Optional[List[str]], Query()] = None,
):
    try:
        suggestions = await dataset_autolabel_detection_service.get_detection_suggestions_map(
            project_id=project_id,
            model_size=model_size,
            status=status,
            only_unlabeled=only_unlabeled,
            engine=engine,
            class_names=class_names,
        )
        return {
            "project_id": project_id,
            "model_size": model_size,
            "engine": engine,
            "status": status,
            "only_unlabeled": only_unlabeled,
            "count": len(suggestions),
            "suggestions": suggestions,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/projects/{project_id}/dataset/autolabel/detection/apply")
async def apply_autolabel_detection(project_id: str, request: DetectionAutoLabelApplyRequest):
    try:
        return await dataset_autolabel_detection_service.apply_detection_suggestions(
            project_id=project_id,
            model_size=request.model_size,
            image_ids=request.image_ids,
            action=request.action,
            box_index=request.box_index,
            override_class_id=request.override_class_id,
            expected_suggestion_updated_at=request.expected_suggestion_updated_at,
            engine=request.engine,
            class_names=request.class_names,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/projects/{project_id}/dataset/versions")
async def list_dataset_versions(project_id: str):
    try:
        versions = dataset_version_service.list_versions(project_id)
        return {"versions": versions}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/projects/{project_id}/dataset/versions/classification")
async def create_classification_dataset_version(project_id: str, request: CreateClassificationDatasetVersionRequest):
    try:
        version = dataset_version_service.create_classification_version(
            project_id=project_id,
            name=request.name,
            sample_size=request.sample_size,
            balance_classes=request.balance_classes,
            orientation=request.orientation,
            resolution=request.resolution,
            seed=request.seed,
        )
        return version
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/projects/{project_id}/dataset/versions/{version_id}")
async def delete_dataset_version(project_id: str, version_id: str):
    try:
        return dataset_version_service.delete_version(project_id, version_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/import")
async def import_dataset(project_id: str, request: ImportDatasetRequest):
    try:
        result = await dataset_service.import_dataset(project_id, request.path)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/projects/{project_id}/dataset/scan")
async def scan_dataset(project_id: str, request: ScanDatasetRequest, background_tasks: BackgroundTasks):
    """
    Starts async scan and then validation immediately for MVP flow.
    """
    async def _sequence():
        report, files = await dataset_service.scan_dataset(project_id, request.path)
        await dataset_service.validate_dataset(project_id, files)

    # Fast API Background tasks run in threadpool usually or post-response
    # But since we need async broadcast, we use create_task loop if not using background_tasks properly with async
    # background_tasks.add_task(_sequence) # This might require _sequence to be sync or properly handled
    
    # Better to just schedule on event loop for this simple engine
    spawn(_sequence())
    
    return {"status": "scan_started", "message": "Progress will be sent via WebSocket"}

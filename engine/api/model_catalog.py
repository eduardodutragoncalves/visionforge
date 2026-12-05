import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, SecretStr

from engine.services.model_catalog_service import model_catalog_service
from engine.services.dataset_service import dataset_service

router = APIRouter(prefix="/projects/{project_id}/model-catalog")


class ModelSearchRequest(BaseModel):
    provider: Literal["ultralytics", "kaggle", "roboflow"]
    query: str = Field(min_length=1, max_length=200)
    cursor: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = None


class ModelReference(BaseModel):
    owner: str
    slug: str
    project: str | None = None
    framework: str | None = None
    variation: str | None = None
    version: int | None = None
    model_id: str | None = None


class ModelDownloadRequest(BaseModel):
    provider: Literal["ultralytics", "kaggle", "roboflow"]
    reference: ModelReference
    api_key: SecretStr | None = None


class ModelPreviewRequest(BaseModel):
    path: str


class ModelMappingRequest(BaseModel):
    class_mapping: dict[int, str | None]


class ModelRegisterRequest(ModelMappingRequest):
    import_id: str = Field(pattern=r"^[a-f0-9]{32}$")


@router.post("/search")
async def search_models(project_id: str, request: ModelSearchRequest):
    try:
        token = request.api_key.get_secret_value() if request.api_key else None
        task = dataset_service.get_dataset(project_id)["task"]
        return await asyncio.to_thread(model_catalog_service.search, request.provider, request.query, request.cursor, token, task)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/download")
async def download_model(project_id: str, request: ModelDownloadRequest):
    try:
        token = request.api_key.get_secret_value() if request.api_key else None
        task = dataset_service.get_dataset(project_id)["task"]
        return await asyncio.to_thread(
            model_catalog_service.download, project_id, request.provider, request.reference.dict(exclude_none=True), token, task,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/preview")
async def preview_model(project_id: str, request: ModelPreviewRequest):
    try:
        task = dataset_service.get_dataset(project_id)["task"]
        return await asyncio.to_thread(model_catalog_service.preview_file, project_id, request.path, task)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("")
async def register_model(project_id: str, request: ModelRegisterRequest):
    try:
        return model_catalog_service.register(project_id, request.import_id, request.class_mapping)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/{variant_id}/classes")
async def update_model_classes(project_id: str, variant_id: str, request: ModelMappingRequest):
    try:
        return model_catalog_service.update_mapping(project_id, variant_id, request.class_mapping)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

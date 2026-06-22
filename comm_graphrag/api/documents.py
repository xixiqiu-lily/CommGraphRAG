import logging
import shutil
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from comm_graphrag.core.config import get_settings
from comm_graphrag.core.security import verify_api_key
from comm_graphrag.schemas.dto import TaskCreateResponse, TaskStatusResponse, UploadResponse
from comm_graphrag.services.pipeline import IngestionPipeline
from comm_graphrag.services.task_manager import RedisTaskStoreError, task_manager

router = APIRouter(prefix="/api/documents", tags=["documents"])
logger = logging.getLogger(__name__)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(_: None = Depends(verify_api_key), file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持 PDF 文件")

    settings = get_settings()
    save_path = Path(settings.upload_dir) / file.filename
    with save_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = IngestionPipeline().ingest_pdf(save_path, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return UploadResponse(**result)


@router.post("/upload_async", response_model=TaskCreateResponse)
async def upload_document_async(
    background_tasks: BackgroundTasks,
    _: None = Depends(verify_api_key),
    file: UploadFile = File(...),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持 PDF 文件")

    settings = get_settings()
    try:
        task = task_manager.create_task(file.filename)
    except RedisTaskStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    save_path = Path(settings.upload_dir) / f"{task['task_id']}_{Path(file.filename).name}"

    try:
        with save_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as exc:
        _safe_update_task(task["task_id"], status="failed", stage="failed", progress=100, message="文件保存失败", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    _safe_update_task(task["task_id"], status="pending", stage="pending", progress=10, message="文件已保存，等待入库")
    background_tasks.add_task(_run_ingestion_task, task["task_id"], save_path, file.filename)
    return TaskCreateResponse(
        task_id=task["task_id"],
        filename=file.filename,
        status="pending",
        message="任务已创建，后台入库中",
    )


@router.get("/tasks", response_model=list[TaskStatusResponse])
def list_document_tasks(limit: int = 20):
    try:
        return task_manager.list_tasks(limit=limit)
    except RedisTaskStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
def get_document_task(task_id: str):
    try:
        task = task_manager.get_task(task_id)
    except RedisTaskStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return TaskStatusResponse(**task)


def _run_ingestion_task(task_id: str, pdf_path: Path, original_filename: str) -> None:
    _safe_update_task(task_id, status="running", stage="parsing", progress=20, message="文档解析和入库中")
    try:
        result = IngestionPipeline(progress_callback=_task_progress_callback(task_id)).ingest_pdf(pdf_path, original_filename)
    except Exception as exc:
        _safe_update_task(
            task_id,
            status="failed",
            stage="failed",
            progress=100,
            message="文档入库失败",
            error=str(exc),
        )
        return
    _safe_update_task(
        task_id,
        status="success",
        stage="success",
        progress=100,
        message="文档入库完成",
        result=result,
    )


def _safe_update_task(task_id: str, **kwargs) -> None:
    try:
        task_manager.update_task(task_id, **kwargs)
    except RedisTaskStoreError as exc:
        logger.error("Failed to update Redis upload task %s: %s", task_id, exc)


def _task_progress_callback(task_id: str):
    def _callback(stage: str, progress: float, message: str) -> None:
        _safe_update_task(task_id, status="running", stage=stage, progress=progress, message=message)

    return _callback

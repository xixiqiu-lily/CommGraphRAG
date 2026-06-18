import shutil
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from comm_graphrag.core.config import get_settings
from comm_graphrag.schemas.dto import TaskCreateResponse, TaskStatusResponse, UploadResponse
from comm_graphrag.services.pipeline import IngestionPipeline
from comm_graphrag.services.task_manager import task_manager

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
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
async def upload_document_async(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持 PDF 文件")

    settings = get_settings()
    task = task_manager.create_task(file.filename)
    save_path = Path(settings.upload_dir) / f"{task['task_id']}_{Path(file.filename).name}"

    try:
        with save_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as exc:
        task_manager.update_task(
            task["task_id"],
            status="failed",
            stage="failed",
            message="文件保存失败",
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    task_manager.update_task(task["task_id"], status="pending", stage="ingesting", message="文件已保存，等待入库")
    background_tasks.add_task(_run_ingestion_task, task["task_id"], save_path, file.filename)
    return TaskCreateResponse(
        task_id=task["task_id"],
        filename=file.filename,
        status="pending",
        message="任务已创建，后台入库中",
    )


@router.get("/tasks", response_model=list[TaskStatusResponse])
def list_document_tasks(limit: int = 20):
    return task_manager.list_tasks(limit=limit)


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
def get_document_task(task_id: str):
    task = task_manager.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return TaskStatusResponse(**task)


def _run_ingestion_task(task_id: str, pdf_path: Path, original_filename: str) -> None:
    task_manager.update_task(task_id, status="running", stage="ingesting", message="文档入库中")
    try:
        result = IngestionPipeline().ingest_pdf(pdf_path, original_filename)
    except Exception as exc:
        task_manager.update_task(
            task_id,
            status="failed",
            stage="failed",
            message="文档入库失败",
            error=str(exc),
        )
        return
    task_manager.update_task(
        task_id,
        status="success",
        stage="done",
        message="文档入库完成",
        result=result,
    )

import shutil
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from comm_graphrag.core.config import get_settings
from comm_graphrag.schemas.dto import UploadResponse
from comm_graphrag.services.pipeline import IngestionPipeline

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

    return UploadResponse(**result, message="上传、解析、入库、建图完成")

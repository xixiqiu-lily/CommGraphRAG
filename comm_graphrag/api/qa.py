from fastapi import APIRouter, HTTPException

from comm_graphrag.schemas.dto import AskRequest, AskResponse, CompareRequest, CompareResponse
from comm_graphrag.services.rag import RAGService

router = APIRouter(prefix="/api/qa", tags=["qa"])


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        return RAGService().ask(req.question, mode=req.mode, top_k=req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest):
    try:
        service = RAGService()
        vector = service.ask(req.question, mode="vector", top_k=req.top_k)
        graph = service.ask(req.question, mode="graph", top_k=req.top_k)
        return {"question": req.question, "vector": vector, "graph": graph}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

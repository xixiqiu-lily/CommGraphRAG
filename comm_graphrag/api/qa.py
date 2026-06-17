from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from comm_graphrag.schemas.dto import AskRequest, AskResponse, CompareRequest, CompareResponse
from comm_graphrag.services.rag import RAGService

router = APIRouter(prefix="/api/qa", tags=["qa"])


def _agent_service(rag_service: RAGService | None = None):
    from comm_graphrag.services.agent_graph import AgentGraphService

    return AgentGraphService(rag_service=rag_service)


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        if req.mode in {"agent", "auto"}:
            return _agent_service().ask(req.question, mode=req.mode, top_k=req.top_k)
        return RAGService().ask(req.question, mode=req.mode, top_k=req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/ask_async", response_model=AskResponse)
async def ask_async(req: AskRequest):
    """异步 FastAPI 入口：把阻塞型 Milvus/Neo4j/LLM 调用放到线程池里，避免阻塞 event loop。"""
    try:
        if req.mode in {"agent", "auto"}:
            return await run_in_threadpool(_agent_service().ask, req.question, req.mode, req.top_k)
        return await run_in_threadpool(RAGService().ask, req.question, req.mode, req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest):
    try:
        service = RAGService()
        vector = service.ask(req.question, mode="vector", top_k=req.top_k)
        graph = service.ask(req.question, mode="graph", top_k=req.top_k)
        hybrid = service.ask(req.question, mode="hybrid", top_k=req.top_k)
        agent = _agent_service(rag_service=service).ask(req.question, mode="agent", top_k=req.top_k)
        return {"question": req.question, "vector": vector, "graph": graph, "hybrid": hybrid, "agent": agent}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

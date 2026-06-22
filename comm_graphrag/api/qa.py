import logging
import uuid
from typing import Callable

from fastapi import APIRouter, HTTPException
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from comm_graphrag.core.config import get_settings
from comm_graphrag.schemas.dto import AskRequest, AskResponse, CompareRequest, CompareResponse
from comm_graphrag.services.conversation_memory import ConversationMemory
from comm_graphrag.services.rag import RAGService

router = APIRouter(prefix="/api/qa", tags=["qa"])
logger = logging.getLogger(__name__)


def _agent_service(rag_service: RAGService | None = None):
    from comm_graphrag.services.agent_graph import AgentGraphService

    return AgentGraphService(rag_service=rag_service)


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        return _ask_with_memory(req, _ask_without_memory)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/ask_async", response_model=AskResponse)
async def ask_async(req: AskRequest):
    """异步 FastAPI 入口：把阻塞型 Milvus/Neo4j/LLM 调用放到线程池里，避免阻塞 event loop。"""
    try:
        return await run_in_threadpool(_ask_with_memory, req, _ask_without_memory)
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


def _ask_without_memory(req: AskRequest, conversation_history: list[dict]) -> dict:
    if req.mode in {"agent", "auto"}:
        return _agent_service().ask(req.question, mode=req.mode, top_k=req.top_k, conversation_history=conversation_history)
    return RAGService().ask(req.question, mode=req.mode, top_k=req.top_k, conversation_history=conversation_history)


def _ask_with_memory(req: AskRequest, ask_func: Callable[[AskRequest, list[dict]], dict]) -> dict:
    settings = get_settings()
    session_id = req.session_id or str(uuid.uuid4())
    memory_used = False
    history: list[dict] = []

    if settings.memory_enabled and req.use_memory:
        try:
            memory = ConversationMemory()
            history = memory.get_recent_history(session_id, settings.memory_max_turns)
            memory_used = True
        except RedisError as exc:
            logger.warning("Conversation memory disabled for session %s because Redis is unavailable: %s", session_id, exc)

    response = ask_func(req, history if memory_used else [])
    response["session_id"] = session_id
    response["memory_used"] = memory_used
    response["memory_turns"] = len(history) // 2 if memory_used else 0

    if memory_used:
        try:
            ConversationMemory().append_turn(session_id, req.question, response.get("answer", ""))
        except RedisError as exc:
            logger.warning("Conversation memory write failed for session %s: %s", session_id, exc)
            response["memory_used"] = False
            response["memory_turns"] = 0

    return response

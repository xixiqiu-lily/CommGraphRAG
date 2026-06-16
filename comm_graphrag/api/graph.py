from fastapi import APIRouter, HTTPException

from comm_graphrag.schemas.dto import GraphResponse
from comm_graphrag.services.graph_store import Neo4jGraphStore

router = APIRouter(prefix="/api/graph", tags=["graph"])


@router.get("/snapshot", response_model=GraphResponse)
def snapshot(limit: int = 120):
    try:
        return Neo4jGraphStore().graph_snapshot(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

from fastapi import APIRouter, HTTPException

from comm_graphrag.schemas.dto import EvalQuestion, EvalResponse
from comm_graphrag.services.evaluator import EvaluationService

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/questions", response_model=list[EvalQuestion])
def questions():
    try:
        return EvaluationService().load_questions()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/run", response_model=EvalResponse)
def run(limit: int = 30, top_k: int = 5):
    try:
        return EvaluationService().run(limit=limit, top_k=top_k, save_csv=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

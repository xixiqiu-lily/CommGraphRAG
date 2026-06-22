from fastapi import APIRouter, Depends, HTTPException

from comm_graphrag.core.security import verify_api_key
from comm_graphrag.schemas.dto import EvalQuestion, EvalResponse
from comm_graphrag.services.evaluator import EvaluationService

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/questions", response_model=list[EvalQuestion])
def questions(_: None = Depends(verify_api_key)):
    try:
        return EvaluationService().load_questions()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/run", response_model=EvalResponse)
def run(limit: int = 30, top_k: int = 5, _: None = Depends(verify_api_key)):
    try:
        return EvaluationService().run(limit=limit, top_k=top_k, save_csv=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

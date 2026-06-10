from typing import Literal
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int
    entities: int
    relations: int
    message: str
    duplicate: bool = False
    llm_triples: int = 0


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    mode: Literal["vector", "graph"] = "graph"
    top_k: int = Field(default=5, ge=1, le=20)


class SourceChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    mode: str
    answer: str
    sources: list[SourceChunk]
    graph_context: list[dict] = []


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)


class CompareResponse(BaseModel):
    question: str
    vector: AskResponse
    graph: AskResponse


class GraphResponse(BaseModel):
    nodes: list[dict]
    edges: list[dict]


class EvalQuestion(BaseModel):
    id: str
    category: str
    question: str
    expected_keywords: list[str]
    expected_graph_entities: list[str] = []


class EvalRow(BaseModel):
    id: str
    category: str
    question: str
    expected_keywords: list[str]
    expected_graph_entities: list[str]
    vector_answer: str
    graph_answer: str
    vector_keyword_score: float
    graph_keyword_score: float
    vector_source_count: int
    graph_source_count: int
    graph_context_count: int
    human_score_vector: str = ""
    human_score_graph: str = ""
    human_comment: str = ""


class EvalResponse(BaseModel):
    total: int
    rows: list[EvalRow]

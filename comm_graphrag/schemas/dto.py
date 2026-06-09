from typing import Literal, Optional
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int
    entities: int
    relations: int
    message: str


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

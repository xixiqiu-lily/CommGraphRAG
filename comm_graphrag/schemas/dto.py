from typing import Any, Literal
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


class TaskCreateResponse(BaseModel):
    task_id: str
    filename: str
    status: str
    message: str


class TaskStatusResponse(BaseModel):
    task_id: str
    filename: str
    status: str
    stage: str = ""
    progress: float = 0.0
    document_id: str = ""
    message: str = ""
    result: dict | None = None
    error: str = ""
    created_at: str = ""
    updated_at: str = ""


AskMode = Literal["vector", "graph", "hybrid", "agent", "auto"]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    # vector: 只走 Milvus；graph: Milvus + Neo4j；hybrid: vector + keyword + graph 加权；agent/auto: 先路由再选工具。
    mode: AskMode = "agent"
    top_k: int = Field(default=5, ge=1, le=20)
    session_id: str | None = None
    use_memory: bool = True


class SourceChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    score: float = 0.0
    text: str
    vector_score: float = 0.0
    keyword_score: float = 0.0
    graph_score: float = 0.0
    final_score: float = 0.0
    rerank_score: float = 0.0
    base_score_norm: float = 0.0


class Citation(BaseModel):
    index: int
    filename: str
    chunk_id: str
    score: float
    text_preview: str


class TraceEvent(BaseModel):
    step: str
    detail: str
    meta: dict[str, Any] = {}


class AskResponse(BaseModel):
    question: str
    mode: str
    routed_mode: str | None = None
    answer: str
    sources: list[SourceChunk]
    citations: list[Citation] = []
    graph_context: list[dict] = []
    graph_paths: list[dict] = []
    trace: list[TraceEvent] = []
    latency_ms: float = 0.0
    session_id: str | None = None
    memory_used: bool = False
    memory_turns: int = 0


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)


class CompareResponse(BaseModel):
    question: str
    vector: AskResponse
    graph: AskResponse
    hybrid: AskResponse | None = None
    agent: AskResponse | None = None


class GraphResponse(BaseModel):
    nodes: list[dict]
    edges: list[dict]


class EvalQuestion(BaseModel):
    id: str
    category: str
    question: str
    expected_keywords: list[str]
    expected_graph_entities: list[str] = []
    expected_relation_chains: list[list[str]] = []
    expected_source_files: list[str] = []


class EvalRow(BaseModel):
    id: str
    category: str
    question: str
    expected_keywords: str
    expected_graph_entities: str
    expected_relation_chains: str = ""
    expected_source_files: str = ""
    vector_answer: str
    graph_answer: str
    hybrid_answer: str = ""
    agent_answer: str = ""
    vector_keyword_score: float
    graph_keyword_score: float
    hybrid_keyword_score: float = 0.0
    agent_keyword_score: float = 0.0
    vector_entity_score: float = 0.0
    graph_entity_score: float = 0.0
    hybrid_entity_score: float = 0.0
    agent_entity_score: float = 0.0
    vector_relation_chain_score: float = 0.0
    graph_relation_chain_score: float = 0.0
    hybrid_relation_chain_score: float = 0.0
    agent_relation_chain_score: float = 0.0
    vector_source_diversity_score: float = 0.0
    graph_source_diversity_score: float = 0.0
    hybrid_source_diversity_score: float = 0.0
    agent_source_diversity_score: float = 0.0
    vector_source_count: int
    graph_source_count: int
    hybrid_source_count: int = 0
    agent_source_count: int = 0
    vector_graph_context_count: int = 0
    graph_graph_context_count: int = 0
    hybrid_graph_context_count: int = 0
    agent_graph_context_count: int = 0
    vector_citation_count: int = 0
    graph_citation_count: int = 0
    hybrid_citation_count: int = 0
    agent_citation_count: int = 0
    vector_graph_path_count: int = 0
    graph_graph_path_count: int = 0
    hybrid_graph_path_count: int = 0
    agent_graph_path_count: int = 0
    vector_routed_mode: str | None = None
    graph_routed_mode: str | None = None
    hybrid_routed_mode: str | None = None
    agent_routed_mode: str | None = None
    vector_empty_retrieval: bool = False
    graph_empty_retrieval: bool = False
    hybrid_empty_retrieval: bool = False
    agent_empty_retrieval: bool = False
    vector_avg_rerank_score: float = 0.0
    graph_avg_rerank_score: float = 0.0
    hybrid_avg_rerank_score: float = 0.0
    agent_avg_rerank_score: float = 0.0
    vector_avg_source_score: float = 0.0
    graph_avg_source_score: float = 0.0
    hybrid_avg_source_score: float = 0.0
    agent_avg_source_score: float = 0.0
    vector_latency_ms: float = 0.0
    graph_latency_ms: float = 0.0
    hybrid_latency_ms: float = 0.0
    agent_latency_ms: float = 0.0
    vector_final_score: float = 0.0
    graph_final_score: float = 0.0
    hybrid_final_score: float = 0.0
    agent_final_score: float = 0.0
    score_diff_hybrid_minus_vector: float = 0.0
    score_diff_agent_minus_vector: float = 0.0
    human_score_vector: str = ""
    human_score_graph: str = ""
    human_comment: str = ""


class EvalResponse(BaseModel):
    total: int
    csv_path: str = ""
    md_path: str = ""
    vector_avg_final_score: float = 0.0
    graph_avg_final_score: float = 0.0
    hybrid_avg_final_score: float = 0.0
    agent_avg_final_score: float = 0.0
    summary: dict[str, Any] = {}
    rows: list[dict[str, Any]]

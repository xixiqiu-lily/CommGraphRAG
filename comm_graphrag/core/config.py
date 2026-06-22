from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CommRAGAgent"
    upload_dir: str = "data/uploads"
    parsed_dir: str = "data/parsed"

    redis_url: str = "redis://localhost:6379/0"
    memory_enabled: bool = True
    memory_max_turns: int = 6
    memory_ttl_seconds: int = 86400
    task_status_ttl_seconds: int = 604800
    enable_api_key_auth: bool = False
    api_key: str = "change-me"

    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection: str = "comm_chunks"

    # Embedding provider:
    # - local-hashing: 本地兜底，不依赖网络，dim 默认 384
    # - sentence-transformers: 推荐 BAAI/bge-small-zh-v1.5，dim 需要改成 512
    # - openai-compatible: 使用 OpenAI/豆包/通义等兼容 embeddings API
    embedding_provider: str = "local-hashing"
    embedding_model: str = "local-hashing"
    embedding_dim: int = 384
    embedding_batch_size: int = 32
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.openai.com/v1"

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "commgraphrag123"

    mineru_cmd: str = ""

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"

    # LLM 辅助抽取三元组：没配置 API key 时自动退化为规则抽取。
    enable_llm_relation_extraction: bool = True
    max_llm_relation_chunks: int = 20

    # Hybrid Retrieval 权重。先使用简单分数融合，便于调试和复现。
    hybrid_vector_weight: float = 0.60
    hybrid_keyword_weight: float = 0.25
    hybrid_graph_weight: float = 0.15

    # Rerank 精排配置。默认关闭，保持原始检索排序。
    rerank_provider: str = "none"
    rerank_model: str = ""
    rerank_top_k_multiplier: int = 3
    rerank_weight: float = 0.5

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    def ensure_dirs(self) -> None:
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.parsed_dir).mkdir(parents=True, exist_ok=True)
        Path("data/evaluation").mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings

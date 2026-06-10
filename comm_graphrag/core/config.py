from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "CommGraphRAG"
    upload_dir: str = "data/uploads"
    parsed_dir: str = "data/parsed"

    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection: str = "comm_chunks"

    # MVP 默认使用本地 hashing embedding，避免 HuggingFace 网络依赖。
    # 如需切换 SentenceTransformer，可自行扩展 embeddings.py。
    embedding_model: str = "local-hashing"
    embedding_dim: int = 384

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

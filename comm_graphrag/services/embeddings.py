from __future__ import annotations

from functools import lru_cache
import hashlib
import re

import numpy as np
from openai import OpenAI

from comm_graphrag.core.config import get_settings


class BaseEmbeddingService:
    dim: int

    def encode(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class HashingEmbeddingService(BaseEmbeddingService):
    """本地兜底 embedding。优点是一定能跑；缺点是语义召回能力弱。"""

    def __init__(self, dim: int):
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        text = text.lower()
        return re.findall(r"[a-zA-Z0-9_\-\+\./]+|[\u4e00-\u9fff]", text)

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype="float32")
            for token in self._tokenize(text):
                digest = hashlib.md5(token.encode("utf-8")).hexdigest()
                idx = int(digest, 16) % self.dim
                vec[idx] += 1.0
            vectors.append(_normalize(vec).tolist())
        return vectors


class SentenceTransformerEmbeddingService(BaseEmbeddingService):
    """真实本地 embedding。推荐：BAAI/bge-small-zh-v1.5，dim=512。"""

    def __init__(self, model_name: str, dim: int):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.dim = dim
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        if vectors.shape[1] != self.dim:
            raise ValueError(
                f"Embedding dim mismatch: model returns {vectors.shape[1]}, "
                f"but EMBEDDING_DIM={self.dim}. Please update .env and rebuild Milvus collection."
            )
        return vectors.tolist()


class OpenAICompatibleEmbeddingService(BaseEmbeddingService):
    """OpenAI-compatible embedding，适合接豆包/通义/OpenAI 兼容接口。"""

    def __init__(self, model_name: str, dim: int, api_key: str, base_url: str, batch_size: int = 32):
        if not api_key:
            raise ValueError("EMBEDDING_API_KEY is required when EMBEDDING_PROVIDER=openai-compatible")
        self.model_name = model_name
        self.dim = dim
        self.batch_size = batch_size
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def encode(self, texts: list[str]) -> list[list[float]]:
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            resp = self.client.embeddings.create(model=self.model_name, input=batch)
            vectors = [item.embedding for item in resp.data]
            for v in vectors:
                vec = _normalize(np.asarray(v, dtype="float32"))
                if len(vec) != self.dim:
                    raise ValueError(
                        f"Embedding dim mismatch: API returns {len(vec)}, "
                        f"but EMBEDDING_DIM={self.dim}. Please update .env and rebuild Milvus collection."
                    )
                all_vectors.append(vec.tolist())
        return all_vectors


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm > 0:
        return vec / norm
    return vec


@lru_cache
def get_embedding_service() -> BaseEmbeddingService:
    settings = get_settings()
    provider = settings.embedding_provider.lower().strip()
    model_name = settings.embedding_model

    if provider in {"local", "local-hashing", "hashing"} or model_name == "local-hashing":
        return HashingEmbeddingService(dim=settings.embedding_dim)

    if provider in {"sentence-transformers", "sentence_transformers", "bge"}:
        return SentenceTransformerEmbeddingService(model_name=model_name, dim=settings.embedding_dim)

    if provider in {"openai", "openai-compatible", "api"}:
        return OpenAICompatibleEmbeddingService(
            model_name=model_name,
            dim=settings.embedding_dim,
            api_key=settings.embedding_api_key or settings.openai_api_key,
            base_url=settings.embedding_base_url or settings.openai_base_url,
            batch_size=settings.embedding_batch_size,
        )

    raise ValueError(f"Unknown EMBEDDING_PROVIDER={settings.embedding_provider}")

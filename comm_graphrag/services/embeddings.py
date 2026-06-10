from functools import lru_cache
import hashlib
import re

import numpy as np

from comm_graphrag.core.config import get_settings


class EmbeddingService:
    """Lightweight local embedding fallback.

    MVP 阶段默认使用 hashing trick 生成固定长度向量：
    - 不依赖 HuggingFace 网络下载；
    - 不需要 GPU；
    - 能保证 PDF 分块、Milvus 入库、向量检索、GraphRAG 闭环可运行。

    真实部署时可替换成 BGE / Sentence-BERT / OpenAI / 火山 embedding。
    """

    def __init__(self, dim: int | None = None):
        self.dim = dim or get_settings().embedding_dim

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
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec.tolist())
        return vectors


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()

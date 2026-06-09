from functools import lru_cache
import hashlib
import re

import numpy as np


class EmbeddingService:
    """
    Lightweight local embedding fallback.

    This version does not need HuggingFace or GPU.
    It uses a hashing trick to convert text into fixed-length vectors.
    It is enough for MVP demos:
    - PDF chunks can be embedded
    - Milvus can store/search vectors
    - GraphRAG pipeline can run end-to-end

    Later you can replace it with SentenceTransformer or an API embedding model.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        text = text.lower()
        tokens = re.findall(r"[a-zA-Z0-9_\-\+\./]+|[\u4e00-\u9fff]", text)
        return tokens

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []

        for text in texts:
            vec = np.zeros(self.dim, dtype="float32")
            tokens = self._tokenize(text)

            for token in tokens:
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

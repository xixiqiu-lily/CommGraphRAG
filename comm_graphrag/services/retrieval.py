from __future__ import annotations

import re
from typing import Any

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.embeddings import BaseEmbeddingService
from comm_graphrag.services.graph_store import Neo4jGraphStore
from comm_graphrag.services.milvus_store import MilvusStore
from comm_graphrag.services.reranker import BaseReranker, get_reranker


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,}|[\u4e00-\u9fff]{2,}", (text or "").lower())


def keyword_score(query: str, text: str) -> float:
    q_terms = list(dict.fromkeys(tokenize(query)))
    if not q_terms:
        return 0.0
    t = (text or "").lower()
    hit = sum(1 for term in q_terms if term in t)
    return round(hit / len(q_terms), 4)


class HybridRetriever:
    """Hybrid Retrieval: Milvus 向量召回 + Neo4j keyword 召回 + graph evidence 加权。"""

    def __init__(self, embedder: BaseEmbeddingService, vector_store: MilvusStore, graph_store: Neo4jGraphStore):
        self.settings = get_settings()
        self.embedder = embedder
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.reranker: BaseReranker = get_reranker(
            provider=self.settings.rerank_provider,
            model_name=self.settings.rerank_model,
            weight=self.settings.rerank_weight,
        )

    def vector_search(self, question: str, top_k: int) -> list[dict[str, Any]]:
        if not self.reranker.enabled:
            hits = self._vector_candidates(question, top_k=top_k)
            return hits

        candidate_k = self._candidate_top_k(top_k)
        hits = self._vector_candidates(question, top_k=candidate_k)
        return self.reranker.rerank(question, hits, top_k=top_k)

    def _vector_candidates(self, question: str, top_k: int) -> list[dict[str, Any]]:
        query_vec = self.embedder.encode([question])[0]
        hits = self.vector_store.search(query_vec, top_k=top_k)
        return [self._normalize_hit(h, vector_score=float(h.get("score", 0.0))) for h in hits]

    def hybrid_search(self, question: str, top_k: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        # 1) 向量召回多取一些候选
        candidate_k = self._candidate_top_k(top_k) if self.reranker.enabled else top_k * 3
        vector_hits = self._vector_candidates(question, top_k=max(candidate_k, 10))

        # 2) 关键词召回：从 Neo4j chunk 文本中找候选
        keywords = tokenize(question)[:8]
        keyword_hits = self.graph_store.search_chunks_by_keywords(keywords, limit=max(candidate_k, 10))
        keyword_hits = [self._normalize_hit(h, keyword_score=float(h.get("keyword_score", 0.0))) for h in keyword_hits]

        # 3) 合并候选
        by_id: dict[str, dict[str, Any]] = {}
        for h in vector_hits + keyword_hits:
            chunk_id = h.get("chunk_id")
            if not chunk_id:
                continue
            old = by_id.get(chunk_id, {})
            merged = {**old, **h}
            merged["vector_score"] = max(float(old.get("vector_score", 0.0)), float(h.get("vector_score", 0.0)))
            merged["keyword_score"] = max(
                float(old.get("keyword_score", 0.0)),
                float(h.get("keyword_score", 0.0)),
                keyword_score(question, h.get("text", "")),
            )
            by_id[chunk_id] = merged

        candidates = list(by_id.values())
        graph_context = self.graph_store.expand_by_chunks([h["chunk_id"] for h in candidates], limit=80)

        # 4) graph_score：被图谱扩展命中的 chunk 加权
        graph_count: dict[str, int] = {}
        for item in graph_context:
            cid = item.get("chunk_id")
            if cid:
                graph_count[cid] = graph_count.get(cid, 0) + 1
        max_graph = max(graph_count.values(), default=1)

        for h in candidates:
            cid = h.get("chunk_id")
            h["graph_score"] = round(graph_count.get(cid, 0) / max_graph, 4)
            h["final_score"] = round(
                self.settings.hybrid_vector_weight * float(h.get("vector_score", 0.0)) +
                self.settings.hybrid_keyword_weight * float(h.get("keyword_score", 0.0)) +
                self.settings.hybrid_graph_weight * float(h.get("graph_score", 0.0)),
                4,
            )
            h["score"] = h["final_score"]

        candidates.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)
        final_hits = candidates[:top_k] if not self.reranker.enabled else self.reranker.rerank(question, candidates, top_k=top_k)
        final_chunk_ids = {h.get("chunk_id") for h in final_hits}
        filtered_graph_context = [
            item for item in graph_context
            if item.get("chunk_id") in final_chunk_ids
        ]
        return final_hits, filtered_graph_context

    def _candidate_top_k(self, top_k: int) -> int:
        multiplier = max(int(self.settings.rerank_top_k_multiplier or 1), 1)
        return max(top_k * multiplier, top_k)

    @staticmethod
    def _normalize_hit(
        hit: dict[str, Any],
        vector_score: float = 0.0,
        keyword_score: float = 0.0,
        graph_score: float = 0.0,
    ) -> dict[str, Any]:
        item = dict(hit)
        item.setdefault("score", vector_score or keyword_score or graph_score)
        item["vector_score"] = max(float(item.get("vector_score", 0.0)), vector_score, float(item.get("score", 0.0)) if vector_score else 0.0)
        item["keyword_score"] = max(float(item.get("keyword_score", 0.0)), keyword_score)
        item["graph_score"] = max(float(item.get("graph_score", 0.0)), graph_score)
        item["final_score"] = float(item.get("final_score", item.get("score", 0.0)))
        item.setdefault("rerank_score", 0.0)
        item.setdefault("document_id", "")
        item.setdefault("filename", "")
        item.setdefault("text", "")
        return item

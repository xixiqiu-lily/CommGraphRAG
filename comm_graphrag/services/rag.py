from __future__ import annotations

import time
from typing import Any

from comm_graphrag.services.embeddings import get_embedding_service
from comm_graphrag.services.entity_extractor import CommunicationEntityExtractor
from comm_graphrag.services.graph_store import Neo4jGraphStore
from comm_graphrag.services.llm_client import LLMClient
from comm_graphrag.services.milvus_store import MilvusStore
from comm_graphrag.services.query_router import QueryRouter
from comm_graphrag.services.retrieval import HybridRetriever


class RAGService:
    def __init__(self):
        self.embedder = get_embedding_service()
        self.vector_store = MilvusStore()
        self.graph_store = Neo4jGraphStore()
        self.llm = LLMClient()
        self.router = QueryRouter()
        self.extractor = CommunicationEntityExtractor()
        self.retriever = HybridRetriever(self.embedder, self.vector_store, self.graph_store)

    def ask(self, question: str, mode: str = "agent", top_k: int = 5, conversation_history: list[dict] | None = None) -> dict:
        start = time.perf_counter()
        trace: list[dict[str, Any]] = []

        requested_mode = mode
        routed_mode = mode
        if mode in {"agent", "auto"}:
            decision = self.router.route(question)
            routed_mode = decision.routed_mode
            trace.append({
                "step": "query_router",
                "detail": decision.reason,
                "meta": {"requested_mode": requested_mode, "routed_mode": routed_mode, "keywords": decision.keywords},
            })
        else:
            trace.append({
                "step": "query_router",
                "detail": "用户指定检索模式，跳过自动路由",
                "meta": {"requested_mode": requested_mode, "routed_mode": routed_mode},
            })

        if routed_mode == "vector":
            hits = self.vector_search_tool(question, top_k=top_k)
            graph_context: list[dict] = []
            graph_paths: list[dict] = []
            trace.append({"step": "tool_call", "detail": "vector_search_tool", "meta": {"top_k": top_k, "hit_count": len(hits)}})

        elif routed_mode == "graph":
            hits = self.vector_search_tool(question, top_k=top_k)
            graph_context = self.graph_search_tool([h["chunk_id"] for h in hits], limit=50)
            graph_paths = self.graph_path_search_tool(question, max_hops=3, limit=20)
            trace.extend([
                {"step": "tool_call", "detail": "vector_search_tool", "meta": {"top_k": top_k, "hit_count": len(hits)}},
                {"step": "tool_call", "detail": "graph_search_tool", "meta": {"context_count": len(graph_context)}},
                {"step": "tool_call", "detail": "graph_path_search_tool", "meta": {"path_count": len(graph_paths)}},
            ])

        elif routed_mode == "hybrid":
            hits, graph_context = self.hybrid_search_tool(question, top_k=top_k)
            graph_paths = self.graph_path_search_tool(question, max_hops=3, limit=20)
            trace.extend([
                {"step": "tool_call", "detail": "hybrid_search_tool", "meta": {"top_k": top_k, "hit_count": len(hits)}},
                {"step": "tool_call", "detail": "graph_path_search_tool", "meta": {"path_count": len(graph_paths)}},
            ])
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        context = self._build_context(hits, graph_context, graph_paths, conversation_history=conversation_history)
        answer = self.llm.answer(question, context)
        trace.append({"step": "tool_call", "detail": "answer_generate_tool", "meta": {"context_chars": len(context)}})

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "question": question,
            "mode": requested_mode,
            "routed_mode": routed_mode,
            "answer": answer,
            "sources": hits,
            "citations": self._build_citations(hits),
            "graph_context": graph_context,
            "graph_paths": graph_paths,
            "trace": trace,
            "latency_ms": latency_ms,
        }

    # -------- Agent Tools --------
    def vector_search_tool(self, question: str, top_k: int = 5) -> list[dict]:
        return self.retriever.vector_search(question, top_k=top_k)

    def graph_search_tool(self, chunk_ids: list[str], limit: int = 40) -> list[dict]:
        return self.graph_store.expand_by_chunks(chunk_ids, limit=limit)

    def hybrid_search_tool(self, question: str, top_k: int = 5) -> tuple[list[dict], list[dict]]:
        return self.retriever.hybrid_search(question, top_k=top_k)

    def graph_path_search_tool(self, question: str, max_hops: int = 3, limit: int = 20) -> list[dict]:
        entities = self.extractor.extract_entities(question)
        entity_names = [e.name for e in entities]
        return self.graph_store.find_paths_by_entities(entity_names, max_hops=max_hops, limit=limit)

    # -------- Response helpers --------
    @staticmethod
    def _build_citations(hits: list[dict]) -> list[dict]:
        citations = []
        for i, h in enumerate(hits, start=1):
            text = h.get("text", "") or ""
            citations.append({
                "index": i,
                "filename": h.get("filename", ""),
                "chunk_id": h.get("chunk_id", ""),
                "score": round(float(h.get("score", h.get("final_score", 0.0)) or 0.0), 4),
                "text_preview": text[:180].replace("\n", " "),
            })
        return citations

    @staticmethod
    def _build_context(
        hits: list[dict],
        graph_context: list[dict],
        graph_paths: list[dict] | None = None,
        conversation_history: list[dict] | None = None,
    ) -> str:
        vector_part = []
        for i, h in enumerate(hits, start=1):
            vector_part.append(
                f"[Source {i}] file={h.get('filename')} chunk_id={h.get('chunk_id')} "
                f"score={float(h.get('score', 0.0)):.4f} "
                f"vector={float(h.get('vector_score', 0.0)):.4f} "
                f"keyword={float(h.get('keyword_score', 0.0)):.4f} "
                f"graph={float(h.get('graph_score', 0.0)):.4f} "
                f"rerank={float(h.get('rerank_score', 0.0)):.4f}\n{h.get('text')}"
            )

        graph_part = []
        for item in graph_context:
            entity = item.get("entity")
            neighbor = item.get("neighbor")
            relation = item.get("relation_type") or item.get("edge_label")
            if entity and neighbor:
                graph_part.append(f"{entity} --{relation}-- {neighbor}")
            elif entity:
                graph_part.append(f"chunk mentions entity: {entity} ({item.get('entity_type')})")

        path_part = []
        for p in graph_paths or []:
            if p.get("path_text"):
                path_part.append(p["path_text"])

        memory_part = RAGService._build_memory_context(conversation_history or [])

        return "\n\n".join([
            memory_part,
            "# Retrieved document chunks with citation ids",
            "\n\n".join(vector_part) if vector_part else "No vector retrieval chunks.",
            "# One-hop graph evidence",
            "\n".join(sorted(set(graph_part))) if graph_part else "No one-hop graph evidence.",
            "# Multi-hop graph paths",
            "\n".join(sorted(set(path_part))) if path_part else "No multi-hop graph paths.",
        ]).strip()

    @staticmethod
    def _build_memory_context(conversation_history: list[dict]) -> str:
        if not conversation_history:
            return ""
        lines = ["# 历史对话"]
        for message in conversation_history:
            role = "用户" if message.get("role") == "user" else "助手"
            content = str(message.get("content", "")).strip()
            if content:
                lines.append(f"{role}：{content}")
        return "\n".join(lines)

from comm_graphrag.services.embeddings import get_embedding_service
from comm_graphrag.services.graph_store import Neo4jGraphStore
from comm_graphrag.services.llm_client import LLMClient
from comm_graphrag.services.milvus_store import MilvusStore


class RAGService:
    def __init__(self):
        self.embedder = get_embedding_service()
        self.vector_store = MilvusStore()
        self.graph_store = Neo4jGraphStore()
        self.llm = LLMClient()

    def ask(self, question: str, mode: str = "graph", top_k: int = 5) -> dict:
        query_vec = self.embedder.encode([question])[0]
        hits = self.vector_store.search(query_vec, top_k=top_k)
        graph_context = []
        if mode == "graph":
            graph_context = self.graph_store.expand_by_chunks([h["chunk_id"] for h in hits], limit=40)

        context = self._build_context(hits, graph_context if mode == "graph" else [])
        answer = self.llm.answer(question, context)
        return {
            "question": question,
            "mode": mode,
            "answer": answer,
            "sources": hits,
            "graph_context": graph_context,
        }

    @staticmethod
    def _build_context(hits: list[dict], graph_context: list[dict]) -> str:
        vector_part = []
        for i, h in enumerate(hits, start=1):
            vector_part.append(
                f"[Chunk {i}] file={h.get('filename')} score={h.get('score'):.4f}\n{h.get('text')}"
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
        return "\n\n".join([
            "# Vector retrieval chunks",
            "\n\n".join(vector_part),
            "# Knowledge graph expansion",
            "\n".join(sorted(set(graph_part))) if graph_part else "No graph expansion.",
        ])

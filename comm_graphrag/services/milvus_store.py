from typing import Any

from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.chunker import TextChunk


class MilvusStore:
    def __init__(self):
        self.settings = get_settings()
        connections.connect(alias="default", host=self.settings.milvus_host, port=str(self.settings.milvus_port))
        self.collection = self._ensure_collection()

    def _ensure_collection(self) -> Collection:
        name = self.settings.milvus_collection
        if utility.has_collection(name):
            collection = Collection(name)
            current_dim = self._get_embedding_dim(collection)
            configured_dim = self.settings.embedding_dim
            if current_dim is not None and current_dim != configured_dim:
                raise RuntimeError(
                    "Milvus collection embedding dimension mismatch: "
                    f"collection '{name}' uses dim={current_dim}, "
                    f"but EMBEDDING_DIM={configured_dim}. "
                    "Set EMBEDDING_DIM to match the existing collection, or reset stores / "
                    "delete the old collection and upload documents again."
                )
            collection.load()
            return collection

        fields = [
            FieldSchema(name="pk", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="document_id", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="filename", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=8192),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.settings.embedding_dim),
        ]
        schema = CollectionSchema(fields=fields, description="Communication domain document chunks")
        collection = Collection(name=name, schema=schema)
        collection.create_index(
            field_name="embedding",
            index_params={"metric_type": "IP", "index_type": "HNSW", "params": {"M": 16, "efConstruction": 200}},
        )
        collection.load()
        return collection

    @staticmethod
    def _get_embedding_dim(collection: Collection) -> int | None:
        for field in collection.schema.fields:
            if field.name == "embedding":
                dim = field.params.get("dim")
                return int(dim) if dim is not None else None
        return None

    def delete_document(self, document_id: str) -> None:
        # Milvus delete expression is useful for manual re-indexing. Normal duplicate upload is skipped in pipeline.
        self.collection.delete(expr=f'document_id == "{document_id}"')
        self.collection.flush()
        self.collection.load()

    def upsert_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.insert([
            [c.chunk_id for c in chunks],
            [c.document_id for c in chunks],
            [c.filename for c in chunks],
            [c.text[:7900] for c in chunks],
            embeddings,
        ])
        self.collection.flush()
        self.collection.load()

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[dict[str, Any]]:
        results = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=top_k * 3,
            output_fields=["chunk_id", "document_id", "filename", "text"],
        )
        hits: list[dict[str, Any]] = []
        seen_chunk_ids: set[str] = set()
        for hit in results[0]:
            entity = hit.entity
            item = {
                "chunk_id": entity.get("chunk_id"),
                "document_id": entity.get("document_id"),
                "filename": entity.get("filename"),
                "text": entity.get("text"),
                "score": float(hit.score),
            }
            if not item["chunk_id"] or item["chunk_id"] in seen_chunk_ids:
                continue
            seen_chunk_ids.add(item["chunk_id"])
            hits.append(item)
            if len(hits) >= top_k:
                break
        return hits

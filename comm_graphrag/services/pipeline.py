import hashlib
from pathlib import Path

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.chunker import TextChunker
from comm_graphrag.services.embeddings import get_embedding_service
from comm_graphrag.services.entity_extractor import CommunicationEntityExtractor
from comm_graphrag.services.graph_store import Neo4jGraphStore
from comm_graphrag.services.milvus_store import MilvusStore
from comm_graphrag.services.parser import PdfParser


class IngestionPipeline:
    def __init__(self):
        self.settings = get_settings()
        self.parser = PdfParser()
        self.chunker = TextChunker(chunk_size=900, overlap=150)
        self.embedder = get_embedding_service()
        self.vector_store = MilvusStore()
        self.graph_store = Neo4jGraphStore()
        self.extractor = CommunicationEntityExtractor()

    def ingest_pdf(self, pdf_path: Path, original_filename: str) -> dict:
        document_id = self._document_id(pdf_path, original_filename)
        text = self.parser.parse(pdf_path, document_id)
        if not text.strip():
            raise ValueError("PDF 解析结果为空：可能是扫描版 PDF。建议先 OCR 或配置 MinerU。")

        chunks = self.chunker.split(document_id=document_id, filename=original_filename, text=text)
        embeddings = self.embedder.encode([c.text for c in chunks])
        self.vector_store.upsert_chunks(chunks, embeddings)
        self.graph_store.write_document(document_id, original_filename, chunks)

        entity_count = 0
        relation_count = 0
        for chunk in chunks:
            entities = self.extractor.extract_entities(chunk.text)
            relations = self.extractor.extract_relations(chunk.text, entities)
            entity_count += len(entities)
            relation_count += len(relations)
            self.graph_store.write_chunk_entities(chunk, entities, relations)

        return {
            "document_id": document_id,
            "filename": original_filename,
            "chunks": len(chunks),
            "entities": entity_count,
            "relations": relation_count,
        }

    @staticmethod
    def _document_id(pdf_path: Path, filename: str) -> str:
        digest = hashlib.sha1(pdf_path.read_bytes() + filename.encode("utf-8")).hexdigest()[:16]
        return f"doc_{digest}"

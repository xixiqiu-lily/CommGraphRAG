import hashlib
from pathlib import Path
from typing import Callable

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.chunker import TextChunker
from comm_graphrag.services.embeddings import get_embedding_service
from comm_graphrag.services.entity_extractor import CommunicationEntityExtractor
from comm_graphrag.services.graph_store import Neo4jGraphStore
from comm_graphrag.services.milvus_store import MilvusStore
from comm_graphrag.services.parser import PdfParser


class IngestionPipeline:
    def __init__(self, progress_callback: Callable[[str, float, str], None] | None = None):
        self.settings = get_settings()
        self.progress_callback = progress_callback
        self.parser = PdfParser()
        self.chunker = TextChunker(chunk_size=900, overlap=150)
        self.embedder = get_embedding_service()
        self.vector_store = MilvusStore()
        self.graph_store = Neo4jGraphStore()
        self.extractor = CommunicationEntityExtractor()

    def ingest_pdf(self, pdf_path: Path, original_filename: str) -> dict:
        pdf_bytes = pdf_path.read_bytes()
        content_sha1 = hashlib.sha1(pdf_bytes).hexdigest()
        document_id = self._document_id(pdf_bytes)

        if self.graph_store.document_exists(document_id):
            stats = self.graph_store.document_stats(document_id)
            return {
                "document_id": document_id,
                "filename": stats.get("filename") or original_filename,
                "chunks": stats.get("chunks", 0),
                "entities": stats.get("entities", 0),
                "relations": stats.get("relations", 0),
                "duplicate": True,
                "llm_triples": 0,
                "message": "检测到相同 PDF 内容，已跳过去重，未重复写入 Milvus 和 Neo4j",
            }

        text = self.parser.parse(pdf_path, document_id)
        self._report_progress("parsing", 30, "PDF 解析完成")
        if not text.strip():
            raise ValueError("PDF 解析结果为空：可能是扫描版 PDF。建议先 OCR 或配置 MinerU。")

        chunks = self.chunker.split(document_id=document_id, filename=original_filename, text=text)
        self._report_progress("chunking", 45, "文本分块完成")
        embeddings = self.embedder.encode([c.text for c in chunks])
        self._report_progress("embedding", 65, "向量生成完成")
        self.vector_store.upsert_chunks(chunks, embeddings)
        self.graph_store.write_document(document_id, original_filename, chunks, content_sha1=content_sha1)
        self._report_progress("indexing", 80, "向量索引和文档节点写入完成")

        entity_count = 0
        relation_count = 0
        llm_triples = 0
        self._report_progress("graph_building", 85, "开始构建知识图谱关系")
        for idx, chunk in enumerate(chunks):
            use_llm = idx < self.settings.max_llm_relation_chunks
            entities, relations, meta = self.extractor.extract(chunk.text, use_llm=use_llm)
            entity_count += len(entities)
            relation_count += len(relations)
            llm_triples += int(meta.get("llm_triples", 0))
            self.graph_store.write_chunk_entities(chunk, entities, relations)
        self._report_progress("graph_building", 95, "知识图谱关系写入完成")

        return {
            "document_id": document_id,
            "filename": original_filename,
            "chunks": len(chunks),
            "entities": entity_count,
            "relations": relation_count,
            "duplicate": False,
            "llm_triples": llm_triples,
            "message": "上传、解析、入库、建图完成",
        }

    @staticmethod
    def _document_id(pdf_bytes: bytes) -> str:
        digest = hashlib.sha1(pdf_bytes).hexdigest()[:16]
        return f"doc_{digest}"

    def _report_progress(self, stage: str, progress: float, message: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback(stage, progress, message)

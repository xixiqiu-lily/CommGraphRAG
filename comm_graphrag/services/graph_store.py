from __future__ import annotations

from neo4j import GraphDatabase

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.chunker import TextChunk
from comm_graphrag.services.entity_extractor import Entity, Relation


class Neo4jGraphStore:
    def __init__(self):
        settings = get_settings()
        self.driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
        self._ensure_constraints()

    def close(self) -> None:
        self.driver.close()

    def _ensure_constraints(self) -> None:
        queries = [
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
        ]
        with self.driver.session() as session:
            for q in queries:
                session.run(q)

    def document_exists(self, document_id: str) -> bool:
        with self.driver.session() as session:
            record = session.run(
                "MATCH (d:Document {id:$id}) RETURN count(d) AS cnt",
                id=document_id,
            ).single()
            return bool(record and record["cnt"] > 0)

    def document_stats(self, document_id: str) -> dict:
        query = """
        MATCH (d:Document {id:$id})
        OPTIONAL MATCH (d)-[:CONTAINS]->(ch:Chunk)
        OPTIONAL MATCH (ch)-[:MENTIONS]->(e:Entity)
        OPTIONAL MATCH (e)-[r:RELATED_TO]-(:Entity)
        RETURN d.id AS document_id,
               d.filename AS filename,
               count(DISTINCT ch) AS chunks,
               count(DISTINCT e) AS entities,
               count(DISTINCT r) AS relations
        """
        with self.driver.session() as session:
            record = session.run(query, id=document_id).single()
            if not record:
                return {"document_id": document_id, "filename": "", "chunks": 0, "entities": 0, "relations": 0}
            return dict(record)

    def write_document(self, document_id: str, filename: str, chunks: list[TextChunk], content_sha1: str = "") -> None:
        with self.driver.session() as session:
            session.run(
                """
                MERGE (d:Document {id:$id})
                ON CREATE SET d.created_at=datetime()
                SET d.filename=$filename, d.content_sha1=$content_sha1, d.updated_at=datetime()
                """,
                id=document_id,
                filename=filename,
                content_sha1=content_sha1,
            )
            for c in chunks:
                session.run(
                    """
                    MERGE (ch:Chunk {id:$chunk_id})
                    ON CREATE SET ch.created_at=datetime()
                    SET ch.text=$text, ch.index=$index, ch.filename=$filename, ch.document_id=$document_id
                    WITH ch
                    MATCH (d:Document {id:$document_id})
                    MERGE (d)-[:CONTAINS]->(ch)
                    """,
                    chunk_id=c.chunk_id,
                    text=c.text[:2000],
                    index=c.chunk_index,
                    filename=c.filename,
                    document_id=c.document_id,
                )

    def write_chunk_entities(self, chunk: TextChunk, entities: list[Entity], relations: list[Relation]) -> None:
        with self.driver.session() as session:
            for e in entities:
                session.run(
                    """
                    MERGE (ent:Entity {name:$name})
                    ON CREATE SET ent.created_at=datetime()
                    SET ent.type=coalesce(nullif($type, 'UNKNOWN'), ent.type, 'UNKNOWN')
                    WITH ent
                    MATCH (ch:Chunk {id:$chunk_id})
                    MERGE (ch)-[:MENTIONS]->(ent)
                    """,
                    name=e.name,
                    type=e.type,
                    chunk_id=chunk.chunk_id,
                )
            for r in relations:
                session.run(
                    """
                    MERGE (a:Entity {name:$source})
                    ON CREATE SET a.created_at=datetime()
                    SET a.type=coalesce(nullif($source_type, 'UNKNOWN'), a.type, 'UNKNOWN')
                    MERGE (b:Entity {name:$target})
                    ON CREATE SET b.created_at=datetime()
                    SET b.type=coalesce(nullif($target_type, 'UNKNOWN'), b.type, 'UNKNOWN')
                    MERGE (a)-[rel:RELATED_TO {type:$relation}]->(b)
                    ON CREATE SET rel.created_at=datetime()
                    SET rel.evidence=$evidence, rel.extractor=$extractor, rel.updated_at=datetime()
                    """,
                    source=r.source,
                    target=r.target,
                    source_type=r.source_type,
                    target_type=r.target_type,
                    relation=r.relation,
                    evidence=r.evidence,
                    extractor=r.extractor,
                )

    def expand_by_chunks(self, chunk_ids: list[str], limit: int = 30) -> list[dict]:
        """一跳图谱扩展：chunk -> entity -> neighbor。"""
        if not chunk_ids:
            return []
        query = """
        MATCH (ch:Chunk)-[:MENTIONS]->(e:Entity)
        WHERE ch.id IN $chunk_ids
        OPTIONAL MATCH (e)-[r:RELATED_TO]-(n:Entity)
        RETURN ch.id AS chunk_id, e.name AS entity, e.type AS entity_type,
               type(r) AS edge_label, r.type AS relation_type, r.extractor AS extractor,
               n.name AS neighbor, n.type AS neighbor_type
        LIMIT $limit
        """
        with self.driver.session() as session:
            records = session.run(query, chunk_ids=chunk_ids, limit=limit)
            return [dict(r) for r in records]

    def search_chunks_by_keywords(self, keywords: list[str], limit: int = 20) -> list[dict]:
        """关键词召回，用于 Hybrid Retrieval 的 BM25/keyword 分支。
        这里使用 Neo4j 中保存的 chunk 文本做轻量关键词匹配，避免额外引入 Elasticsearch。
        """
        keywords = [k.lower() for k in keywords if k and len(k.strip()) >= 2]
        if not keywords:
            return []
        query = """
        MATCH (ch:Chunk)
        WHERE any(k IN $keywords WHERE toLower(ch.text) CONTAINS k)
        WITH ch,
             size([k IN $keywords WHERE toLower(ch.text) CONTAINS k]) AS hit_terms
        RETURN ch.id AS chunk_id,
               ch.document_id AS document_id,
               ch.filename AS filename,
               ch.text AS text,
               toFloat(hit_terms) / size($keywords) AS keyword_score
        ORDER BY keyword_score DESC
        LIMIT $limit
        """
        with self.driver.session() as session:
            return [dict(r) for r in session.run(query, keywords=keywords, limit=limit)]

    def find_paths_by_entities(self, entity_names: list[str], max_hops: int = 3, limit: int = 20) -> list[dict]:
        """多跳图谱检索：从问题实体出发，查 1~3 跳 Entity-RELATED_TO-Entity 路径。"""
        names = [x.lower() for x in entity_names if x]
        if not names:
            return []
        max_hops = max(1, min(max_hops, 3))
        query = f"""
        MATCH p=(e:Entity)-[:RELATED_TO*1..{max_hops}]-(n:Entity)
        WHERE toLower(e.name) IN $names
        WITH p LIMIT $limit
        RETURN [node IN nodes(p) | node.name] AS nodes,
               [rel IN relationships(p) | coalesce(rel.type, type(rel))] AS relations,
               [rel IN relationships(p) | rel.evidence] AS evidence
        """
        paths = []
        seen = set()
        with self.driver.session() as session:
            for r in session.run(query, names=names, limit=limit):
                nodes = list(r["nodes"] or [])
                relations = list(r["relations"] or [])
                evidence = list(r["evidence"] or [])
                key = (tuple(nodes), tuple(relations))
                if key in seen or len(nodes) < 2:
                    continue
                seen.add(key)
                paths.append({
                    "nodes": nodes,
                    "relations": relations,
                    "evidence": [x for x in evidence if x],
                    "path_text": self._format_path(nodes, relations),
                })
        return paths

    @staticmethod
    def _format_path(nodes: list[str], relations: list[str]) -> str:
        parts = []
        for i, node in enumerate(nodes):
            parts.append(str(node))
            if i < len(relations):
                parts.append(f"--{relations[i]}-->")
        return " ".join(parts)

    def graph_snapshot(self, limit: int = 200) -> dict:
        """返回前端可视化用的知识图谱快照。

        改进点：
        1. 优先展示所有 Document 节点，避免 LIMIT 被第一个文档占满；
        2. Document 节点使用 document_id 作为唯一 id，filename 只作为 label；
        3. 每个文档只展示少量 Chunk，避免一个 PDF 的 Chunk 太多挤掉其他文件；
        4. 再补充 Chunk->Entity 和 Entity->Entity 关系。
        """

        nodes: dict[str, dict] = {}
        edges: list[dict] = []
        edge_id = 0

        def add_node(node_id: str, label: str, group: str) -> None:
            nodes[node_id] = {
                "id": node_id,
                "label": label,
                "group": group,
            }

        def add_edge(source: str, target: str, label: str) -> None:
            nonlocal edge_id
            edges.append({
                "id": edge_id,
                "from": source,
                "to": target,
                "label": label,
            })
            edge_id += 1

        with self.driver.session() as session:
            # 1. 先取所有文档节点，保证多个 PDF 都能显示
            doc_records = session.run(
                """
                MATCH (d:Document)
                RETURN d.id AS document_id, d.filename AS filename
                ORDER BY d.created_at DESC
                LIMIT 30
                """
            )

            document_ids: list[str] = []
            for record in doc_records:
                document_id = record["document_id"]
                filename = record["filename"] or document_id
                doc_node_id = f"doc:{document_id}"

                document_ids.append(document_id)
                add_node(doc_node_id, filename, "Document")

            # 2. 每个文档展示最多 5 个 chunk，避免第一个文件占满图
            for document_id in document_ids:
                chunk_records = session.run(
                    """
                    MATCH (d:Document {id:$document_id})-[:CONTAINS]->(ch:Chunk)
                    RETURN d.id AS document_id,
                           d.filename AS filename,
                           ch.id AS chunk_id,
                           ch.index AS chunk_index
                    ORDER BY ch.index ASC
                    LIMIT 5
                    """,
                    document_id=document_id,
                )

                for record in chunk_records:
                    doc_node_id = f"doc:{record['document_id']}"
                    chunk_node_id = f"chunk:{record['chunk_id']}"
                    chunk_label = f"Chunk {record['chunk_index']}"

                    add_node(chunk_node_id, chunk_label, "Chunk")
                    add_edge(doc_node_id, chunk_node_id, "CONTAINS")

            # 3. 展示 chunk 提到的实体
            mention_records = session.run(
                """
                MATCH (d:Document)-[:CONTAINS]->(ch:Chunk)-[:MENTIONS]->(e:Entity)
                WHERE d.id IN $document_ids
                RETURN ch.id AS chunk_id,
                       e.name AS entity_name,
                       e.type AS entity_type
                LIMIT $limit
                """,
                document_ids=document_ids,
                limit=limit,
            )

            for record in mention_records:
                chunk_node_id = f"chunk:{record['chunk_id']}"
                entity_node_id = f"entity:{record['entity_name']}"
                entity_label = record["entity_name"]
                entity_group = record["entity_type"] or "Entity"

                add_node(entity_node_id, entity_label, entity_group)
                add_edge(chunk_node_id, entity_node_id, "MENTIONS")

            # 4. 展示实体之间的关系
            relation_records = session.run(
                """
                MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity)
                RETURN a.name AS source,
                       b.name AS target,
                       coalesce(r.type, type(r)) AS relation_type
                LIMIT $limit
                """,
                limit=limit,
            )

            for record in relation_records:
                source_node_id = f"entity:{record['source']}"
                target_node_id = f"entity:{record['target']}"

                add_node(source_node_id, record["source"], "Entity")
                add_node(target_node_id, record["target"], "Entity")
                add_edge(source_node_id, target_node_id, record["relation_type"] or "RELATED_TO")

        return {
            "nodes": list(nodes.values()),
            "edges": edges,
        }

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

    def graph_snapshot(self, limit: int = 120) -> dict:
        query = """
        MATCH (n)-[r]->(m)
        WHERE n:Document OR n:Chunk OR n:Entity
        RETURN labels(n) AS source_labels,
               CASE WHEN n.name IS NOT NULL THEN n.name WHEN n.filename IS NOT NULL THEN n.filename ELSE n.id END AS source,
               labels(m) AS target_labels,
               CASE WHEN m.name IS NOT NULL THEN m.name WHEN m.filename IS NOT NULL THEN m.filename ELSE m.id END AS target,
               type(r) AS relation, CASE WHEN r.type IS NOT NULL THEN r.type ELSE type(r) END AS relation_type
        LIMIT $limit
        """
        nodes = {}
        edges = []
        with self.driver.session() as session:
            for idx, record in enumerate(session.run(query, limit=limit)):
                s = record["source"]
                t = record["target"]
                nodes[s] = {"id": s, "label": s, "group": record["source_labels"][-1]}
                nodes[t] = {"id": t, "label": t, "group": record["target_labels"][-1]}
                edges.append({"id": idx, "from": s, "to": t, "label": record["relation_type"]})
        return {"nodes": list(nodes.values()), "edges": edges}

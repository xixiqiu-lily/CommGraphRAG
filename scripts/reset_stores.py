from pymilvus import connections, utility
from neo4j import GraphDatabase
from comm_graphrag.core.config import get_settings

settings = get_settings()
connections.connect(alias="default", host=settings.milvus_host, port=str(settings.milvus_port))
if utility.has_collection(settings.milvus_collection):
    utility.drop_collection(settings.milvus_collection)
    print(f"Dropped Milvus collection: {settings.milvus_collection}")

driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
with driver.session() as session:
    session.run("MATCH (n) DETACH DELETE n")
print("Cleared Neo4j graph")
driver.close()

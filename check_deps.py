"""Check actual dependencies from Neo4j"""
from app.storage.neo4j_connector import Neo4jConnector

c = Neo4jConnector()

print("=== ACTUAL DEPENDENCY CHAIN FROM NEO4J ===\n")

# Get main.py deps
query = """
MATCH (f:File)-[:DEPENDS_ON]->(t:File) 
WHERE f.path = 'main.py'
RETURN t.path as dep
"""
r = c.run_query(query)
print("1. main.py directly imports:")
for row in r:
    print(f"   - {row['dep']}")

main_deps = [row['dep'] for row in r]

print("\n2. What those files import:")
for dep in main_deps:
    query2 = """
    MATCH (f:File {path: $path})-[:DEPENDS_ON]->(t:File) 
    RETURN t.path as dep
    """
    r2 = c.run_query(query2, {"path": dep})
    if r2:
        print(f"   {dep} imports:")
        for row in r2:
            print(f"      - {row['dep']}")

c.close()

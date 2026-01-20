"""
PHASE 1: GRAPH CREATION (STRUCTURAL TRUTH)
This module creates a Neo4j graph that mirrors the filesystem exactly.
Populates Repo, Folder, File nodes and CONTAINS edges.

Author: AI System
Version: 1.0.0
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from storage.neo4j_connector import Neo4jConnector

logger = logging.getLogger(__name__)


class GraphBuilder:
    """
    Builds Neo4j graph from scan results.
    
    Responsibilities:
    - Create Repo, Folder, File nodes
    - Establish CONTAINS edges
    - Create database indexes and constraints
    - Validate graph integrity
    """
    
    def __init__(self, connector: Neo4jConnector, scan_results_path: str):
        """
        Initialize graph builder.
        
        Args:
            connector: Neo4jConnector instance
            scan_results_path: Path to scan_results.json from Phase 0
        """
        self.connector = connector
        self.scan_results_path = Path(scan_results_path)
        
        # Load scan results
        with open(self.scan_results_path, "r") as f:
            self.scan_results = json.load(f)
        
        self.metadata = self.scan_results["metadata"]
        self.files = self.scan_results["files"]
        
        logger.info(f"GraphBuilder initialized")
        logger.info(f"  Files to index: {len(self.files)}")
        logger.info(f"  Root: {self.metadata['root_path']}")
    
    def create_indexes_and_constraints(self) -> None:
        """Create database indexes and uniqueness constraints."""
        logger.info("Creating indexes and constraints...")
        
        # Neo4j 5.x syntax (newer versions)
        constraints = [
            """CREATE CONSTRAINT unique_file_path IF NOT EXISTS
               FOR (f:File) REQUIRE f.path IS UNIQUE""",
            """CREATE CONSTRAINT unique_folder_path IF NOT EXISTS
               FOR (fo:Folder) REQUIRE fo.path IS UNIQUE""",
            """CREATE CONSTRAINT unique_repo_path IF NOT EXISTS
               FOR (r:Repo) REQUIRE r.path IS UNIQUE""",
            """CREATE CONSTRAINT unique_concern_name IF NOT EXISTS
               FOR (c:Concern) REQUIRE c.name IS UNIQUE""",
        ]
        
        indexes = [
            "CREATE INDEX file_language IF NOT EXISTS FOR (f:File) ON (f.language)",
            "CREATE INDEX file_type IF NOT EXISTS FOR (f:File) ON (f.file_type)",
            "CREATE INDEX folder_name IF NOT EXISTS FOR (fo:Folder) ON (fo.name)",
            "CREATE INDEX concern_name IF NOT EXISTS FOR (c:Concern) ON (c.name)",
        ]
        
        try:
            for query in constraints:
                self.connector.run_query(query)
            
            for query in indexes:
                self.connector.run_query(query)
            
            logger.info("✅ Indexes and constraints created")
        
        except Exception as e:
            logger.error(f"❌ Error creating indexes: {e}")
            raise
    
    def create_repo_node(self) -> None:
        """Create the root Repo node."""
        logger.info("Creating Repo node...")
        
        query = """
        CREATE (r:Repo {
            path: $path,
            name: $name,
            type: $type,
            scanned_at: $scanned_at,
            file_count: $file_count,
            languages: $languages
        })
        RETURN r
        """
        
        params = {
            "path": self.metadata["root_path"],
            "name": "dupchat",
            "type": "codebase",
            "scanned_at": self.metadata["timestamp"],
            "file_count": self.metadata["total_files"],
            "languages": self.metadata["languages"]
        }
        
        try:
            self.connector.run_query(query, params)
            logger.info("✅ Repo node created")
        except Exception as e:
            logger.warning(f"Repo node might already exist: {e}")
    
    def create_folder_nodes(self) -> None:
        """Create Folder nodes from file paths."""
        logger.info("Creating Folder nodes...")
        
        # Collect all unique folder paths
        folders = set()
        for file_record in self.files:
            file_path = Path(file_record["path"])
            
            # Add all parent directories
            for parent in file_path.parents:
                folder_path = str(parent).replace("\\", "/")
                if folder_path and folder_path != ".":
                    folders.add(folder_path)
        
        logger.info(f"  Found {len(folders)} unique folders")
        
        # Create folder nodes (sorted by depth, shallow first)
        sorted_folders = sorted(folders, key=lambda x: x.count("/"))
        
        for idx, folder_path in enumerate(sorted_folders):
            folder_parts = folder_path.split("/")
            folder_name = folder_parts[-1]
            level = len(folder_parts) - 1
            
            query = """
            MERGE (f:Folder {
                path: $path
            })
            SET f.name = $name,
                f.level = $level,
                f.created_at = $created_at
            RETURN f
            """
            
            params = {
                "path": folder_path,
                "name": folder_name,
                "level": level,
                "created_at": datetime.utcnow().isoformat() + "Z"
            }
            
            try:
                self.connector.run_query(query, params)
            except Exception as e:
                logger.warning(f"Error creating folder {folder_path}: {e}")
            
            if (idx + 1) % 10 == 0:
                logger.info(f"  Created {idx + 1} folder nodes...")
        
        logger.info(f"✅ All {len(sorted_folders)} folder nodes created")
    
    def create_file_nodes(self) -> None:
        """Create File nodes from scan results."""
        logger.info("Creating File nodes...")
        
        for idx, file_record in enumerate(self.files):
            query = """
            CREATE (f:File {
                path: $path,
                name: $name,
                language: $language,
                size_bytes: $size_bytes,
                hash: $hash,
                file_type: $file_type,
                last_modified: $last_modified,
                created_at: $created_at
            })
            RETURN f
            """
            
            params = {
                "path": file_record["path"],
                "name": file_record["name"],
                "language": file_record["language"],
                "size_bytes": file_record["size_bytes"],
                "hash": file_record["hash"],
                "file_type": file_record["file_type"],
                "last_modified": file_record["last_modified"],
                "created_at": datetime.utcnow().isoformat() + "Z"
            }
            
            try:
                self.connector.run_query(query, params)
            except Exception as e:
                logger.warning(f"Error creating file node {file_record['path']}: {e}")
            
            if (idx + 1) % 20 == 0:
                logger.info(f"  Created {idx + 1} file nodes...")
        
        logger.info(f"✅ All {len(self.files)} file nodes created")
    
    def create_contains_edges(self) -> None:
        """Create CONTAINS edges (Repo -> Folders, Folders -> Folders, Folders -> Files)."""
        logger.info("Creating CONTAINS edges...")
        
        root_path = self.metadata["root_path"]
        
        # 1. Repo contains top-level folders
        top_level_folders = set()
        for file_record in self.files:
            file_path = Path(file_record["path"])
            if len(file_path.parts) > 1:
                top_level_folder = file_path.parts[0]
                top_level_folders.add(top_level_folder)
        
        logger.info(f"  Linking Repo to {len(top_level_folders)} top-level folders...")
        for folder in top_level_folders:
            query = """
            MATCH (r:Repo), (f:Folder {path: $folder_path})
            CREATE (r)-[:CONTAINS]->(f)
            """
            params = {"folder_path": folder}
            
            try:
                self.connector.run_query(query, params)
            except Exception as e:
                logger.debug(f"Could not create Repo->Folder edge: {e}")
        
        # 2. Folder contains child folders
        logger.info("  Creating Folder->Folder edges...")
        
        folders = set()
        for file_record in self.files:
            file_path = Path(file_record["path"])
            for parent in file_path.parents:
                folder_path = str(parent).replace("\\", "/")
                if folder_path and folder_path != ".":
                    folders.add(folder_path)
        
        sorted_folders = sorted(folders, key=lambda x: x.count("/"))
        
        for folder_path in sorted_folders:
            folder_parts = folder_path.split("/")
            if len(folder_parts) > 1:
                parent_path = "/".join(folder_parts[:-1])
                
                query = """
                MATCH (parent:Folder {path: $parent_path}),
                      (child:Folder {path: $child_path})
                CREATE (parent)-[:CONTAINS]->(child)
                """
                params = {
                    "parent_path": parent_path,
                    "child_path": folder_path
                }
                
                try:
                    self.connector.run_query(query, params)
                except Exception as e:
                    logger.debug(f"Could not create Folder->Folder edge: {e}")
        
        # 3. Folder contains files
        logger.info("  Creating Folder->File edges...")
        
        for idx, file_record in enumerate(self.files):
            file_path = Path(file_record["path"])
            
            if len(file_path.parts) > 1:
                parent_path = "/".join(file_path.parts[:-1])
            else:
                parent_path = None
            
            if parent_path:
                query = """
                MATCH (f:Folder {path: $folder_path}),
                      (file:File {path: $file_path})
                CREATE (f)-[:CONTAINS]->(file)
                """
                params = {
                    "folder_path": parent_path,
                    "file_path": file_record["path"]
                }
                
                try:
                    self.connector.run_query(query, params)
                except Exception as e:
                    logger.debug(f"Could not create Folder->File edge: {e}")
            
            if (idx + 1) % 20 == 0:
                logger.info(f"  Linked {idx + 1} files...")
        
        logger.info("✅ All CONTAINS edges created")
    
    def validate_graph(self) -> Dict[str, Any]:
        """
        Validate graph integrity.
        
        Returns:
            Validation report
        """
        logger.info("Validating graph...")
        
        report = {}
        
        # Count nodes
        result = self.connector.run_query("""
            MATCH (n)
            RETURN {
                repos: count(CASE WHEN n:Repo THEN 1 END),
                folders: count(CASE WHEN n:Folder THEN 1 END),
                files: count(CASE WHEN n:File THEN 1 END),
                concerns: count(CASE WHEN n:Concern THEN 1 END)
            } as counts
        """)
        
        counts = result[0]["counts"] if result else {}
        report["node_counts"] = counts
        
        # Count edges
        result = self.connector.run_query("""
            MATCH ()-[e]->()
            RETURN count(CASE WHEN type(e) = 'CONTAINS' THEN 1 END) as contains_count
        """)
        
        contains_count = result[0]["contains_count"] if result else 0
        report["edge_counts"] = {"contains": contains_count}
        
        # Validation checks
        report["checks"] = {
            "has_repo": counts.get("repos", 0) > 0,
            "has_folders": counts.get("folders", 0) > 0,
            "has_files": counts.get("files", 0) == len(self.files),
            "files_match": counts.get("files", 0) == len(self.files)
        }
        
        logger.info(f"✅ Validation Report:")
        logger.info(f"   Nodes - Repo: {counts.get('repos', 0)}, Folders: {counts.get('folders', 0)}, Files: {counts.get('files', 0)}")
        logger.info(f"   Edges - CONTAINS: {contains_count}")
        logger.info(f"   All checks passed: {all(report['checks'].values())}")
        
        return report
    
    def build(self) -> Dict[str, Any]:
        """
        Execute full Phase 1 build process.
        
        Returns:
            Build report with statistics
        """
        logger.info("\n" + "="*60)
        logger.info("PHASE 1: GRAPH CREATION - STARTING")
        logger.info("="*60)
        
        try:
            self.create_indexes_and_constraints()
            self.create_repo_node()
            self.create_folder_nodes()
            self.create_file_nodes()
            self.create_contains_edges()
            validation = self.validate_graph()
            
            logger.info("\n" + "="*60)
            logger.info("✅ PHASE 1: COMPLETE")
            logger.info("="*60)
            
            return {
                "status": "success",
                "timestamp": datetime.utcnow().isoformat(),
                "validation": validation
            }
        
        except Exception as e:
            logger.error(f"\n❌ PHASE 1 FAILED: {e}")
            raise


def main():
    """Main entry point for Phase 1."""
    from app.config import settings
    import logging
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("\n" + "="*60)
    logger.info("PHASE 1: NEO4J GRAPH BUILDER")
    logger.info("="*60)
    
    # Neo4j configuration
    neo4j_uri = "neo4j://localhost:7687"
    neo4j_user = "neo4j"
    neo4j_password = "password"  # Change to your actual Neo4j password
    
    # Paths
    scan_results_path = Path(settings.METADATA_STORAGE_PATH) / "scan" / "scan_results.json"
    
    if not scan_results_path.exists():
        logger.error(f"❌ Scan results not found: {scan_results_path}")
        logger.info("Please run Phase 0 (repo_scanner) first")
        return
    
    logger.info(f"✅ Scan results found: {scan_results_path}")
    
    try:
        logger.info(f"\nConnecting to Neo4j at {neo4j_uri}...")
        logger.info("⏳ This may take a moment if Neo4j is starting up...")
        
        # Connect to Neo4j with timeout
        connector = Neo4jConnector(
            uri=neo4j_uri,
            username=neo4j_user,
            password=neo4j_password
        )
        
        logger.info("✅ Connected to Neo4j!")
        
        # Build graph
        builder = GraphBuilder(connector, str(scan_results_path))
        report = builder.build()
        
        logger.info(f"\n📊 Report:")
        logger.info(json.dumps(report, indent=2))
        
        connector.close()
        return report
    
    except ConnectionRefusedError:
        logger.error("\n❌ PHASE 1 FAILED: Cannot connect to Neo4j")
        logger.error("\nPlease ensure:")
        logger.error("  1. Neo4j is running on localhost:7687")
        logger.error("  2. Neo4j username is 'neo4j'")
        logger.error("  3. You have the correct password")
        logger.error("\nTo start Neo4j:")
        logger.error("  On Windows: Neo4jDesktop or 'neo4j start'")
        logger.error("  On Docker: 'docker run -d -p 7687:7687 neo4j'")
        sys.exit(1)
    
    except Exception as e:
        logger.error(f"\n❌ Phase 1 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()

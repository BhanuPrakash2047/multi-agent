"""
Graph Retriever - Neo4j based retrieval for structural and dependency queries.
"""

import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class GraphRetriever:
    """
    Retrieves information from Neo4j graph.
    
    Supports:
    - Hierarchy traversal (up/down)
    - Dependency traversal (forward/reverse)
    - Concern lookups
    - Path finding between nodes
    """
    
    def __init__(self, neo4j_connector=None):
        """
        Initialize graph retriever.
        
        Args:
            neo4j_connector: Neo4jConnector instance (optional, will try to create)
        """
        self.connector = neo4j_connector
        self.available = False
        
        if self.connector is None:
            try:
                from app.storage.neo4j_connector import Neo4jConnector
                self.connector = Neo4jConnector()
                self.available = True
                logger.info("✅ Graph retriever connected to Neo4j")
            except Exception as e:
                logger.warning(f"⚠️ Neo4j unavailable: {e}")
                self.available = False
    
    def get_file_dependencies(self, file_path: str, direction: str = "both") -> List[Dict]:
        """
        Get files that this file depends on or that depend on this file.
        
        Args:
            file_path: Path to the file
            direction: "forward" (what this uses), "reverse" (what uses this), "both"
            
        Returns:
            List of related file info
        """
        if not self.available:
            return []
            
        results = []
        
        try:
            if direction in ["forward", "both"]:
                # What does this file depend on?
                query = """
                MATCH (f:File {path: $path})-[:DEPENDS_ON]->(dep:File)
                RETURN dep.path as path, dep.language as language, 
                       dep.file_type as file_type, 'depends_on' as relation
                """
                deps = self.connector.run_query(query, {"path": file_path})
                results.extend(deps)
                
            if direction in ["reverse", "both"]:
                # What depends on this file?
                query = """
                MATCH (f:File)-[:DEPENDS_ON]->(target:File {path: $path})
                RETURN f.path as path, f.language as language,
                       f.file_type as file_type, 'depended_by' as relation
                """
                deps = self.connector.run_query(query, {"path": file_path})
                results.extend(deps)
                
            return results
            
        except Exception as e:
            logger.error(f"Error getting dependencies: {e}")
            return []
    
    def get_dependency_chain(self, file_path: str, max_depth: int = 3) -> Dict:
        """
        Get complete dependency chain for a file (recursive traversal).
        
        Args:
            file_path: Starting file path
            max_depth: Maximum traversal depth
            
        Returns:
            Dict with dependency tree structure
        """
        if not self.available:
            return {"file": file_path, "imports": [], "imported_by": []}
        
        try:
            # Get forward chain (what this file imports, recursively)
            forward_query = """
            MATCH path = (f:File {path: $path})-[:DEPENDS_ON*1..%d]->(dep:File)
            WITH dep, length(path) as depth
            RETURN DISTINCT dep.path as path, dep.language as language, 
                   dep.file_type as file_type, min(depth) as depth
            ORDER BY depth, dep.path
            """ % max_depth
            
            forward_deps = self.connector.run_query(forward_query, {"path": file_path})
            
            # Get reverse chain (what imports this file)
            reverse_query = """
            MATCH (f:File)-[:DEPENDS_ON]->(target:File {path: $path})
            RETURN f.path as path, f.language as language, f.file_type as file_type
            """
            reverse_deps = self.connector.run_query(reverse_query, {"path": file_path})
            
            # Build hierarchical structure for forward deps
            imports_by_depth = {}
            for dep in forward_deps:
                depth = dep.get("depth", 1)
                if depth not in imports_by_depth:
                    imports_by_depth[depth] = []
                imports_by_depth[depth].append({
                    "path": dep["path"],
                    "language": dep.get("language", ""),
                    "file_type": dep.get("file_type", "")
                })
            
            return {
                "file": file_path,
                "imports": imports_by_depth,
                "imported_by": [
                    {"path": d["path"], "language": d.get("language", "")} 
                    for d in reverse_deps
                ]
            }
            
        except Exception as e:
            logger.error(f"Error getting dependency chain: {e}")
            return {"file": file_path, "imports": {}, "imported_by": []}
    
    def get_folder_files(self, folder_path: str) -> List[Dict]:
        """
        Get all files in a folder.
        
        Args:
            folder_path: Path to folder
            
        Returns:
            List of file info dicts
        """
        if not self.available:
            return []
            
        try:
            query = """
            MATCH (fo:Folder {path: $path})-[:CONTAINS]->(f:File)
            RETURN f.path as path, f.language as language, f.file_type as file_type
            """
            return self.connector.run_query(query, {"path": folder_path})
        except Exception as e:
            logger.error(f"Error getting folder files: {e}")
            return []
    
    def get_files_by_concern(self, concern: str) -> List[Dict]:
        """
        Get files implementing a specific concern.
        
        Args:
            concern: Concern name (security, logging, error_handling, performance)
            
        Returns:
            List of file info dicts
        """
        if not self.available:
            return []
            
        try:
            query = """
            MATCH (f:File)-[:IMPLEMENTS_CONCERN]->(c:Concern {name: $concern})
            RETURN f.path as path, f.language as language
            """
            return self.connector.run_query(query, {"concern": concern})
        except Exception as e:
            logger.error(f"Error getting files by concern: {e}")
            return []
    
    def get_file_hierarchy(self, file_path: str) -> Dict:
        """
        Get the full hierarchy path for a file.
        
        Args:
            file_path: Path to file
            
        Returns:
            Dict with folder chain and repo info
        """
        if not self.available:
            return {}
            
        try:
            query = """
            MATCH path = (r:Repo)-[:CONTAINS*]->(f:File {path: $path})
            RETURN [n IN nodes(path) | {type: labels(n)[0], path: n.path, name: n.name}] as hierarchy
            """
            result = self.connector.run_query(query, {"path": file_path})
            if result:
                return {"hierarchy": result[0].get("hierarchy", [])}
            return {}
        except Exception as e:
            logger.error(f"Error getting hierarchy: {e}")
            return {}
    
    def find_path_between(self, source: str, target: str) -> List[Dict]:
        """
        Find dependency path between two files.
        
        Args:
            source: Source file path
            target: Target file path
            
        Returns:
            List of files in the path
        """
        if not self.available:
            return []
            
        try:
            query = """
            MATCH path = shortestPath(
                (s:File {path: $source})-[:DEPENDS_ON*..5]->(t:File {path: $target})
            )
            RETURN [n IN nodes(path) | n.path] as file_path
            """
            result = self.connector.run_query(query, {"source": source, "target": target})
            if result:
                return [{"path": p} for p in result[0].get("file_path", [])]
            return []
        except Exception as e:
            logger.error(f"Error finding path: {e}")
            return []
    
    def get_all_folders(self) -> List[Dict]:
        """Get all folders in the repo."""
        if not self.available:
            return []
            
        try:
            query = """
            MATCH (fo:Folder)
            RETURN fo.path as path, fo.name as name, fo.level as level
            ORDER BY fo.level
            """
            return self.connector.run_query(query)
        except Exception as e:
            logger.error(f"Error getting folders: {e}")
            return []
    
    def get_all_files(self) -> List[Dict]:
        """Get all files in the repo."""
        if not self.available:
            return []
            
        try:
            query = """
            MATCH (f:File)
            RETURN f.path as path, f.language as language, f.file_type as file_type
            """
            return self.connector.run_query(query)
        except Exception as e:
            logger.error(f"Error getting files: {e}")
            return []

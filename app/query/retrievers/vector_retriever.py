"""
Vector Retriever - ChromaDB based semantic search for summaries.
"""

import json
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
import os

logger = logging.getLogger(__name__)


class VectorRetriever:
    """
    Retrieves information using vector similarity search.
    
    Collections:
    - repo_summaries: Repository-level overview
    - folder_summaries: Module/folder level summaries
    - file_summaries: Individual file summaries
    """
    
    def __init__(self, storage_path: str = "storage"):
        """
        Initialize vector retriever.
        
        Args:
            storage_path: Path to storage directory
        """
        self.storage_path = Path(storage_path)
        self.metadata_path = self.storage_path / "metadata"
        self.embeddings_path = self.storage_path / "embeddings"
        
        # Initialize embedding model
        self.embeddings = None
        self.client = None
        self.collections = {}
        
        self._init_vector_store()
        self._load_and_index_summaries()
    
    def _init_vector_store(self):
        """Initialize ChromaDB and embedding model."""
        try:
            import chromadb
            from chromadb.config import Settings
            from langchain_community.embeddings import HuggingFaceEmbeddings
            
            # Initialize embeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            
            # Initialize ChromaDB
            self.client = chromadb.PersistentClient(
                path=str(self.embeddings_path / "repo_index"),
                settings=Settings(anonymized_telemetry=False)
            )
            
            # Create collections
            self.collections["file_summaries"] = self.client.get_or_create_collection(
                name="file_summaries",
                metadata={"description": "File-level semantic summaries"}
            )
            
            self.collections["folder_summaries"] = self.client.get_or_create_collection(
                name="folder_summaries", 
                metadata={"description": "Folder-level aggregated summaries"}
            )
            
            self.collections["repo_summary"] = self.client.get_or_create_collection(
                name="repo_summary",
                metadata={"description": "Repository-level overview"}
            )
            
            logger.info("✅ Vector store initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize vector store: {e}")
            raise
    
    def _load_and_index_summaries(self):
        """Load JSON summaries and index them in ChromaDB."""
        try:
            # Check if already indexed
            file_collection = self.collections["file_summaries"]
            if file_collection.count() > 0:
                logger.info(f"✅ Summaries already indexed ({file_collection.count()} files)")
                return
            
            logger.info("📚 Indexing summaries into vector store...")
            
            # Index file summaries
            files_dir = self.metadata_path / "files"
            if files_dir.exists():
                for json_file in files_dir.glob("*.json"):
                    self._index_file_summary(json_file)
            
            # Index folder summaries
            folders_dir = self.metadata_path / "folders"
            if folders_dir.exists():
                for json_file in folders_dir.glob("*.json"):
                    if json_file.name != "repo_summary.json":
                        self._index_folder_summary(json_file)
                
                # Index repo summary
                repo_summary_path = folders_dir / "repo_summary.json"
                if repo_summary_path.exists():
                    self._index_repo_summary(repo_summary_path)
            
            logger.info(f"✅ Indexed {self.collections['file_summaries'].count()} file summaries")
            logger.info(f"✅ Indexed {self.collections['folder_summaries'].count()} folder summaries")
            
        except Exception as e:
            logger.error(f"❌ Error indexing summaries: {e}")
    
    def _index_file_summary(self, json_path: Path):
        """Index a single file summary."""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract key fields for embedding
            identity = data.get("identity", {})
            semantic = data.get("semantic_contract", {})
            summary = data.get("summary", "")
            keywords = data.get("keywords", [])
            
            # Create embedding text
            embed_text = f"""
            File: {identity.get('filename', '')}
            Path: {identity.get('path', '')}
            Responsibility: {semantic.get('primary_responsibility', '')}
            Design Intent: {semantic.get('design_intent', '')}
            Summary: {summary}
            Keywords: {', '.join(keywords[:20]) if keywords else ''}
            """.strip()
            
            # Generate embedding
            embedding = self.embeddings.embed_query(embed_text)
            
            # Add to collection
            doc_id = json_path.stem  # filename without extension
            self.collections["file_summaries"].add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[embed_text],
                metadatas=[{
                    "path": identity.get("path", ""),
                    "filename": identity.get("filename", ""),
                    "language": identity.get("language", ""),
                    "json_path": str(json_path)
                }]
            )
            
        except Exception as e:
            logger.warning(f"Failed to index {json_path}: {e}")
    
    def _index_folder_summary(self, json_path: Path):
        """Index a folder summary."""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            identity = data.get("identity", {})
            contract = data.get("module_contract", {})
            summary = data.get("summary", "")
            keywords = data.get("keywords", [])
            
            embed_text = f"""
            Folder: {identity.get('folder_name', '')}
            Module Type: {identity.get('module_type', '')}
            Capability: {contract.get('capability', '')}
            Responsibilities: {', '.join(contract.get('primary_responsibilities', []))}
            Summary: {summary}
            Keywords: {', '.join(keywords[:20]) if keywords else ''}
            """.strip()
            
            embedding = self.embeddings.embed_query(embed_text)
            
            doc_id = f"folder_{json_path.stem}"
            self.collections["folder_summaries"].add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[embed_text],
                metadatas=[{
                    "folder_name": identity.get("folder_name", ""),
                    "module_type": identity.get("module_type", ""),
                    "json_path": str(json_path)
                }]
            )
            
        except Exception as e:
            logger.warning(f"Failed to index folder {json_path}: {e}")
    
    def _index_repo_summary(self, json_path: Path):
        """Index the repository summary."""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            identity = data.get("identity", {})
            domains = data.get("domains", [])
            summary = data.get("summary", "")
            
            domain_text = "; ".join([
                f"{d.get('name', '')}: {d.get('responsibility', '')}" 
                for d in domains
            ])
            
            embed_text = f"""
            Repository: {identity.get('name', '')}
            Architecture: {identity.get('architecture_pattern', '')}
            Domains: {domain_text}
            Summary: {summary}
            """.strip()
            
            embedding = self.embeddings.embed_query(embed_text)
            
            self.collections["repo_summary"].add(
                ids=["repo_main"],
                embeddings=[embedding],
                documents=[embed_text],
                metadatas=[{"json_path": str(json_path)}]
            )
            
        except Exception as e:
            logger.warning(f"Failed to index repo summary: {e}")
    
    def search_files(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search file summaries by semantic similarity.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of matching file info with scores
        """
        try:
            embedding = self.embeddings.embed_query(query)
            
            results = self.collections["file_summaries"].query(
                query_embeddings=[embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            matches = []
            for i, doc_id in enumerate(results["ids"][0]):
                matches.append({
                    "id": doc_id,
                    "path": results["metadatas"][0][i].get("path", ""),
                    "filename": results["metadatas"][0][i].get("filename", ""),
                    "json_path": results["metadatas"][0][i].get("json_path", ""),
                    "score": 1 - results["distances"][0][i],  # Convert distance to similarity
                    "snippet": results["documents"][0][i][:200]
                })
            
            return matches
            
        except Exception as e:
            logger.error(f"Error searching files: {e}")
            return []
    
    def search_folders(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Search folder summaries by semantic similarity.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of matching folder info
        """
        try:
            embedding = self.embeddings.embed_query(query)
            
            results = self.collections["folder_summaries"].query(
                query_embeddings=[embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            matches = []
            for i, doc_id in enumerate(results["ids"][0]):
                matches.append({
                    "id": doc_id,
                    "folder_name": results["metadatas"][0][i].get("folder_name", ""),
                    "module_type": results["metadatas"][0][i].get("module_type", ""),
                    "json_path": results["metadatas"][0][i].get("json_path", ""),
                    "score": 1 - results["distances"][0][i],
                    "snippet": results["documents"][0][i][:200]
                })
            
            return matches
            
        except Exception as e:
            logger.error(f"Error searching folders: {e}")
            return []
    
    def get_repo_summary(self) -> Optional[Dict]:
        """Get the full repository summary."""
        try:
            repo_path = self.metadata_path / "folders" / "repo_summary.json"
            if repo_path.exists():
                with open(repo_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return None
        except Exception as e:
            logger.error(f"Error loading repo summary: {e}")
            return None
    
    def get_file_summary(self, file_path: str) -> Optional[Dict]:
        """Get full summary for a specific file."""
        try:
            # Convert path to json filename
            clean_name = file_path.replace("/", "_").replace("\\", "_")
            if not clean_name.endswith(".json"):
                clean_name += ".json"
            
            json_path = self.metadata_path / "files" / clean_name
            if json_path.exists():
                with open(json_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return None
        except Exception as e:
            logger.error(f"Error loading file summary: {e}")
            return None
    
    def get_folder_summary(self, folder_name: str) -> Optional[Dict]:
        """Get full summary for a specific folder."""
        try:
            json_path = self.metadata_path / "folders" / f"{folder_name}.json"
            if json_path.exists():
                with open(json_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return None
        except Exception as e:
            logger.error(f"Error loading folder summary: {e}")
            return None
    
    def global_search(self, query: str, top_k: int = 10) -> Dict[str, List]:
        """
        Search across all collections.
        
        Returns:
            Dict with files, folders, and repo matches
        """
        return {
            "files": self.search_files(query, top_k),
            "folders": self.search_folders(query, min(top_k, 8)),
            "repo": self.get_repo_summary()
        }

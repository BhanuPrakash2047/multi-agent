# app/rag/vector_store.py
import os
from typing import List, Dict, Optional
from pathlib import Path
import json
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()
class DepartmentVectorStore:
    """Manages department-wise vector stores"""
    
    @staticmethod
    def _sanitize_metadata(metadata: Dict) -> Dict:
        """
        Convert metadata values to ChromaDB-compatible types.
        ChromaDB only accepts: str, int, float, bool
        
        Args:
            metadata: Dictionary with metadata
            
        Returns:
            Sanitized metadata dictionary
        """
        sanitized = {}
        for key, value in metadata.items():
            if value is None:
                # Skip None values
                continue
            elif isinstance(value, (str, int, float, bool)):
                # Already compatible
                sanitized[key] = value
            elif isinstance(value, (list, tuple)):
                # Convert lists/tuples to comma-separated strings
                sanitized[key] = ",".join(str(v) for v in value)
            elif isinstance(value, dict):
                # Convert dict to JSON string
                import json
                sanitized[key] = json.dumps(value)
            else:
                # Convert any other type to string
                sanitized[key] = str(value)
        return sanitized
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
model_name="sentence-transformers/all-MiniLM-L6-v2"        )
        
        # Initialize ChromaDB client
        embedding_path = Path(settings.EMBEDDING_STORAGE_PATH)
        embedding_path.mkdir(parents=True, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=str(embedding_path),
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        # Create collections for each department
        self.collections = {}
        self.csv_summary_collections = {}  # For CSV summary embeddings
        for dept in settings.DEPARTMENTS:
            self.collections[dept] = self.client.get_or_create_collection(
                name=f"dept_{dept}",
                metadata={"department": dept}
            )
            # Create separate collection for CSV summaries
            self.csv_summary_collections[dept] = self.client.get_or_create_collection(
                name=f"dept_{dept}_csv_summaries",
                metadata={"department": dept, "type": "csv_summary"}
            )
    
    def add_documents(
        self, 
        department: str, 
        chunks: List[Dict]
    ):
        """
        Add document chunks to department vector store
        
        Args:
            department: Department name
            chunks: List of [{text: str, metadata: dict}]
        """
        if not chunks:
            raise ValueError("No chunks provided to add_documents")
        
        if department not in self.collections:
            raise ValueError(f"Invalid department: {department}")
        
        collection = self.collections[department]
        
        # Prepare data for ChromaDB - handle missing keys and sanitize metadata
        texts = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            # Extract text with fallback
            text = chunk.get("text", "") if isinstance(chunk, dict) else ""
            if text and isinstance(text, str):
                text = text.strip()
            
            # Only add non-empty text chunks
            if text:
                texts.append(text)
                raw_metadata = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
                # Sanitize metadata to be ChromaDB-compatible
                sanitized_metadata = self._sanitize_metadata(raw_metadata)
                metadatas.append(sanitized_metadata)
        
        if not texts:
            raise ValueError(f"All {len(chunks)} chunks have empty text content. Cannot add to vector store.")
        
        # Generate unique IDs
        import uuid
        import time
        timestamp = int(time.time() * 1000)
        ids = [f"{department}_{timestamp}_{i}_{uuid.uuid4().hex[:8]}" for i in range(len(texts))]
        
        if not ids or len(ids) == 0:
            raise ValueError("Failed to generate IDs for documents")
        
        # Generate embeddings
        embeddings = self.embeddings.embed_documents(texts)
        
        # Validate embeddings
        if not embeddings or len(embeddings) == 0:
            raise ValueError(f"Embedding generation returned empty: {embeddings}")
        
        if len(embeddings) != len(texts):
            raise ValueError(f"Embedding count mismatch: expected {len(texts)}, got {len(embeddings)}")
        
        # Add to collection - this is where the "Expected IDs to be a non-empty list" error comes from
        try:
            collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
        except ValueError as e:
            # Re-raise with more context
            raise ValueError(
                f"ChromaDB add failed: {str(e)}. "
                f"Details - ids: {len(ids)}, documents: {len(texts)}, embeddings: {len(embeddings)}"
            )
    
    def query_department(
        self, 
        department: str, 
        query: str, 
        top_k: int = 5
    ) -> List[Dict]:
        """
        Query a specific department's vector store
        
        Returns:
            List of results with text and metadata
        """
        if department not in self.collections:
            raise ValueError(f"Invalid department: {department}")
        
        collection = self.collections[department]
        
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Query collection
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    "text": doc,
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "distance": results['distances'][0][i] if results['distances'] else 0,
                    "department": department
                })
        
        return formatted_results
    
    def query_multiple_departments(
        self, 
        departments: List[str], 
        query: str, 
        top_k: int = 5
    ) -> Dict[str, List[Dict]]:
        """
        Query multiple departments and return results per department
        
        Returns:
            {department: [results]}
        """
        results = {}
        for dept in departments:
            if dept in self.collections:
                results[dept] = self.query_department(dept, query, top_k)
            else:
                results[dept] = []
        
        return results
    
    def delete_document(self, department: str, file_path: str):
        """Delete all chunks of a document from vector store"""
        if department not in self.collections:
            return
        
        collection = self.collections[department]
        
        # Find all chunks with this file_path
        results = collection.get(
            where={"file_path": file_path}
        )
        
        if results['ids']:
            collection.delete(ids=results['ids'])
    
    def save_csv_summary(self, department: str, filename: str, summary: Dict):
        """Save CSV summary metadata for structured queries"""
        metadata_path = Path(settings.METADATA_STORAGE_PATH) / department
        metadata_path.mkdir(parents=True, exist_ok=True)
        
        summary_file = metadata_path / f"{filename}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def get_csv_summary(self, department: str, filename: str) -> Optional[Dict]:
        """Get CSV summary metadata"""
        summary_file = Path(settings.METADATA_STORAGE_PATH) / department / f"{filename}_summary.json"
        
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                return json.load(f)
        return None
    
    def add_csv_summary_embedding(self, department: str, filename: str, summary_text: str):
        """
        Store CSV summary as embedding for fast vector-based search
        
        Args:
            department: Department name
            filename: CSV filename
            summary_text: Summary text to embed
        """
        if department not in self.csv_summary_collections:
            return
        
        collection = self.csv_summary_collections[department]
        
        # Generate embedding
        embedding = self.embeddings.embed_query(summary_text)
        
        # Create unique ID
        csv_id = f"{department}_csv_{filename}"
        
        # Add to collection
        collection.add(
            embeddings=[embedding],
            documents=[summary_text],
            metadatas=[{"filename": filename, "department": department}],
            ids=[csv_id]
        )
    
    def search_csv_summaries(self, query: str, departments: List[str], top_k: int = 3) -> List[tuple]:
        """
        Search for relevant CSV files using vector similarity on summaries.
        Returns top_k most relevant CSV files across all departments.
        
        Args:
            query: User query
            departments: List of accessible departments
            top_k: Number of top results to return
            
        Returns:
            List of tuples: [(filename, department), ...]
        """
        all_results = []
        
        try:
            # Generate query embedding
            query_embedding = self.embeddings.embed_query(query)
        except Exception as e:
            print(f"DEBUG: Error generating query embedding: {str(e)}")
            return []
        
        # Search in each department's CSV summary collection
        for dept in departments:
            if dept not in self.csv_summary_collections:
                print(f"DEBUG: CSV summary collection not found for {dept}")
                continue
            
            collection = self.csv_summary_collections[dept]
            
            try:
                # Get collection count first to check if empty
                collection_count = collection.count()
                if collection_count == 0:
                    print(f"DEBUG: CSV summary collection for {dept} is empty")
                    continue
                
                results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(top_k, collection_count),
                    include=["documents", "metadatas", "distances"]
                )
                
                # Extract results
                if results and results.get('metadatas') and results['metadatas'][0]:
                    for metadata in results['metadatas'][0]:
                        filename = metadata.get('filename')
                        if filename:
                            all_results.append((filename, dept))
                            print(f"DEBUG: Found relevant CSV: {filename} in {dept}")
            except Exception as e:
                print(f"DEBUG: Error searching CSV summaries in {dept}: {str(e)}")
                continue
        
        # Return unique results
        unique_results = list(dict.fromkeys(all_results))[:top_k]
        print(f"DEBUG: Returning {len(unique_results)} relevant CSV files")
        return unique_results
    
    def list_csv_files(self, department: str) -> List[str]:
        """List all CSV files that have summaries"""
        metadata_path = Path(settings.METADATA_STORAGE_PATH) / department
        if not metadata_path.exists():
            return []
        
        return [
            f.stem.replace('_summary', '') 
            for f in metadata_path.glob("*_summary.json")
        ]

# Global instance
vector_store = DepartmentVectorStore()
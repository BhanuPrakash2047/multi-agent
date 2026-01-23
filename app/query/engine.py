"""
Query Engine - Main orchestrator for the hybrid retrieval system.
"""

import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

from .classifier import QueryClassifier
from .context_builder import ContextBuilder
from .synthesizer import AnswerSynthesizer
from .query_expander import QueryExpander
from .retrievers import GraphRetriever, VectorRetriever, KeywordRetriever

logger = logging.getLogger(__name__)


class QueryEngine:
    """
    Hybrid Query Engine for codebase question answering.
    
    Combines:
    - Vector search (semantic similarity)
    - Keyword search (exact matches)
    - Graph traversal (structural/dependency queries)
    
    Pipeline:
    1. Classify query → determine type and entities
    2. Plan retrieval → select strategies based on type
    3. Execute retrieval → run selected strategies
    4. Build context → assemble hierarchical context
    5. Synthesize answer → LLM generates response
    """
    
    # Strategy mapping for each query type
    STRATEGY_MAP = {
        "structural": ["keyword", "graph"],
        "dependency": ["graph", "keyword", "vector"],
        "semantic": ["vector", "keyword"],
        "cross_cutting": ["vector", "keyword"],
        "architectural": ["vector"],  # Repo/folder summaries
        "comparison": ["vector", "keyword"],
        "locator": ["keyword", "vector"]
    }
    
    def __init__(
        self,
        storage_path: str = "storage",
        neo4j_connector=None
    ):
        """
        Initialize query engine with all components.
        
        Args:
            storage_path: Path to storage directory
            neo4j_connector: Optional Neo4j connector
        """
        self.storage_path = Path(storage_path)
        
        logger.info("🚀 Initializing Query Engine...")
        
        # Initialize components
        self.classifier = QueryClassifier()
        logger.info("  ✅ Query classifier ready")
        
        self.vector_retriever = VectorRetriever(storage_path)
        logger.info("  ✅ Vector retriever ready")
        
        self.keyword_retriever = KeywordRetriever(str(self.storage_path / "metadata"))
        logger.info("  ✅ Keyword retriever ready")
        
        self.graph_retriever = GraphRetriever(neo4j_connector)
        if self.graph_retriever.available:
            logger.info("  ✅ Graph retriever ready")
        else:
            logger.info("  ⚠️ Graph retriever unavailable (Neo4j not connected)")
        
        self.context_builder = ContextBuilder(str(self.storage_path / "metadata"))
        logger.info("  ✅ Context builder ready")
        
        self.synthesizer = AnswerSynthesizer()
        logger.info("  ✅ Answer synthesizer ready")
        
        # Initialize query expander with indexed terms
        self.query_expander = QueryExpander()
        self.query_expander.set_indexed_terms(
            keywords=list(self.keyword_retriever.keyword_index.keys()),
            functions=list(self.keyword_retriever.function_index.keys()),
            files=list(self.keyword_retriever.file_index.keys())
        )
        logger.info("  ✅ Query expander ready")
        
        logger.info("🎯 Query Engine initialized!")
    
    def query(self, question: str, verbose: bool = False) -> Dict:
        """
        Process a natural language query about the codebase.
        
        Args:
            question: User's question
            verbose: Whether to include debug info
            
        Returns:
            Dict with answer, confidence, sources, and metadata

        """
        logger.info(f"\n{'='*60}")
        logger.info(f"📝 Query: {question}")
        logger.info(f"{'='*60}")
        
        # Step 1: Classify query
        classification = self.classifier.classify(question)
        query_type = classification.get("category", "semantic")
        entities = classification.get("entities", [])
        
        logger.info(f"📊 Classification: {query_type}")
        logger.info(f"🔍 Entities: {entities}")
        
        # Step 2: Plan retrieval strategies
        strategies = self.STRATEGY_MAP.get(query_type, ["vector", "keyword"])
        logger.info(f"📋 Strategies: {strategies}")
        
        # Step 2.5: LLM-guided query expansion (for keyword and vector search)
        expansion_result = self.query_expander.expand_query(question)
        expanded_query = expansion_result.get("expanded_query", question)
        matched_keywords = expansion_result.get("matched_keywords", [])
        matched_functions = expansion_result.get("matched_functions", [])
        matched_files = expansion_result.get("matched_files", [])
        
        logger.info(f"🔄 Query expanded: +{len(expansion_result.get('all_selected', []))} terms")
        logger.info(f"This is the expanded query+{expanded_query}")
        
        # Step 3: Execute retrieval
        vector_results = {"files": [], "folders": [], "repo": None}
        keyword_results = {"files": [], "functions": [], "keywords": []}
        graph_results = {}
        
        if "vector" in strategies:
            # Use EXPANDED query for better vector search
            vector_results = self.vector_retriever.global_search(expanded_query, top_k=10)
            logger.info(f"  Vector: {len(vector_results.get('files', []))} files, {len(vector_results.get('folders', []))} folders")
        
        if "keyword" in strategies:
            # Use MATCHED keywords/functions/files for precise keyword search
            keyword_results = self.keyword_retriever.search(question)
            
            # Search using LLM-matched keywords
            for keyword in matched_keywords:
                kw_matches = self.keyword_retriever.search_by_keyword(keyword)
                keyword_results["keywords"].extend(kw_matches)
            
            # Search using LLM-matched functions - WITH BETTER DEBUG
            logger.info(f"🔍 Searching for {len(matched_functions)} matched functions: {matched_functions}")
            for func in matched_functions:
                func_files = self.keyword_retriever.find_function(func)
                logger.info(f"  Function '{func}' found in: {func_files}")
                
                for f in func_files:
                    # Check if already in results (handle both string and dict formats)
                    existing_paths = []
                    for x in keyword_results.get("functions", []):
                        if isinstance(x, dict):
                            existing_paths.append(x.get("path", ""))
                        else:
                            existing_paths.append(str(x))
                    
                    if f not in existing_paths:
                        keyword_results["functions"].append({"name": func, "path": f})
                        logger.info(f"    ✅ Added function result: {func} -> {f}")
            
            # Search using LLM-matched files
            for file in matched_files:
                file_path = self.keyword_retriever.find_file(file)
                if file_path and file_path not in keyword_results.get("files", []):
                    keyword_results["files"].append(file_path)
            
            # Also search for specific entities from classification
            for entity in entities:
                entity_matches = self.keyword_retriever.search(entity)
                for key in entity_matches:
                    keyword_results[key].extend(entity_matches[key])
                    
            logger.info(f"  Keyword: {len(keyword_results.get('files', []))} files, "
                       f"{len(keyword_results.get('functions', []))} functions, "
                       f"{len(keyword_results.get('keywords', []))} keyword matches")
        
        if "graph" in strategies and self.graph_retriever.available:
            # For dependency queries, get file dependencies
            if query_type == "dependency" and entities:
                for entity in entities:
                    file_path = self.keyword_retriever.find_file(entity)
                    if file_path:
                        # Check if query asks for chain/trace
                        query_lower = question.lower()
                        if any(word in query_lower for word in ["chain", "trace", "recursive", "transitive", "all dependencies"]):
                            # Use recursive dependency chain
                            chain = self.graph_retriever.get_dependency_chain(file_path, max_depth=4)
                            graph_results["dependency_chain"] = chain
                            total_deps = sum(len(deps) for deps in chain.get("imports", {}).values())
                            logger.info(f"  Graph: dependency chain with {total_deps} files found")
                        else:
                            # Just get direct dependencies
                            deps = self.graph_retriever.get_file_dependencies(file_path, "both")
                            graph_results["dependencies"] = deps
                            logger.info(f"  Graph: {len(deps)} dependencies found")
            
            # For structural queries, get folder files
            if query_type == "structural" and entities:
                for entity in entities:
                    # Clean folder name - remove words like "folder", "directory", etc.
                    folder_name = entity.lower()
                    for suffix in [" folder", " directory", " dir", " module", " package"]:
                        folder_name = folder_name.replace(suffix, "")
                    folder_name = folder_name.strip()
                    
                    # Try to find folder files
                    folder_files = self.graph_retriever.get_folder_files(folder_name)
                    if folder_files:
                        graph_results["folder_files"] = folder_files
                        graph_results["folder"] = folder_name
                        logger.info(f"  Graph: {len(folder_files)} files in folder '{folder_name}'")
                        logger.info(f"Execution inside graph and structural query: {folder_files}")
        
        # Step 4: Build context
        context_dict = self.context_builder.build_context(
            query=question,
            query_classification=classification,
            vector_results=vector_results,
            keyword_results=keyword_results,
            graph_results=graph_results
        )
        
        context_str = self.context_builder.format_for_llm(context_dict)
        logger.info(f"📄 Context size: {len(context_str)} chars")
        
        # Step 5: Synthesize answer
        result = self.synthesizer.synthesize(
            query=question,
            context=context_str,
            query_classification=classification
        )
        
        logger.info(f"✅ Answer generated (confidence: {result['confidence']:.0%})")
        
        # Add metadata
        result["query"] = question
        result["classification"] = classification
        
        if verbose:
            result["debug"] = {
                "strategies": strategies,
                "vector_file_count": len(vector_results.get("files", [])),
                "keyword_matches": {k: len(v) for k, v in keyword_results.items()},
                "context_length": len(context_str),
                "graph_available": self.graph_retriever.available
            }
        
        return result
    
    def quick_answer(self, question: str) -> str:
        """
        Get just the answer text (convenience method).
        
        Args:
            question: User's question
            
        Returns:
            Answer string
        """
        result = self.query(question)
        return self.synthesizer.format_response(result)


# Singleton instance
_engine = None

def get_engine() -> QueryEngine:
    """Get or create query engine singleton."""
    global _engine
    if _engine is None:
        _engine = QueryEngine()
    return _engine

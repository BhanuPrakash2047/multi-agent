# app/agents/repo_agent.py
"""
Repo Agent - Answers questions about the codebase using hybrid retrieval.
Uses the Query Engine for multi-strategy search and LLM synthesis.
"""

import logging
from typing import List, Dict, Any, Optional
from app.models.state import GlobalState

logger = logging.getLogger(__name__)


class RepoAgent:
    """
    Repo Agent for codebase question answering.
    
    Capabilities:
    - Structural queries: "What files are in X folder?"
    - Dependency queries: "What calls/uses X?"
    - Semantic queries: "How does X work?"
    - Architectural queries: "What's the overall design?"
    - Cross-cutting queries: "Where is logging used?"
    - Comparison queries: "Difference between X and Y?"
    - Locator queries: "Where is X defined?"
    """
    
    def __init__(self, storage_path: str = "storage"):
        """
        Initialize repo agent with query engine.
        
        Args:
            storage_path: Path to storage directory
        """
        self.storage_path = storage_path
        self._engine = None
        self._initialized = False
    
    def _ensure_initialized(self):
        """Lazy initialization of query engine."""
        if not self._initialized:
            try:
                from app.query.engine import QueryEngine
                self._engine = QueryEngine(storage_path=self.storage_path)
                self._initialized = True
                logger.info("✅ RepoAgent initialized with QueryEngine")
            except Exception as e:
                logger.error(f"❌ Failed to initialize QueryEngine: {e}")
                raise
    
    def execute(self, state: GlobalState, subqueries: List[str]) -> GlobalState:
        """
        Execute repo agent on assigned subqueries.
        
        Args:
            state: Global state from orchestrator
            subqueries: Sub-queries assigned to this agent
            
        Returns:
            Updated state with results
        """
        self._ensure_initialized()
        
        logger.info(f"\n{'='*60}")
        logger.info(f"🔍 RepoAgent processing {len(subqueries)} queries")
        logger.info(f"{'='*60}")
        
        results = []
        total_confidence = 0.0
        all_sources = []
        
        for i, query in enumerate(subqueries, 1):
            logger.info(f"\n[{i}/{len(subqueries)}] {query}")
            
            try:
                result = self._engine.query(query, verbose=True)
                
                results.append({
                    "query": query,
                    "answer": result["answer"],
                    "confidence": result["confidence"],
                    "sources": result["sources"],
                    "query_type": result["query_type"]
                })
                
                total_confidence += result["confidence"]
                all_sources.extend(result["sources"])
                
            except Exception as e:
                logger.error(f"Error processing query '{query}': {e}")
                results.append({
                    "query": query,
                    "answer": f"Error: {str(e)}",
                    "confidence": 0.0,
                    "sources": [],
                    "query_type": "error"
                })
        
        # Aggregate results
        avg_confidence = total_confidence / len(subqueries) if subqueries else 0.0
        unique_sources = list(set(all_sources))
        
        # Combine answers if multiple queries
        if len(results) == 1:
            combined_answer = results[0]["answer"]
        else:
            combined_answer = self._combine_answers(results)
        
        # Update state
        state["repoAgent"] = {
            "isCompleted": True,
            "result": combined_answer,
            "confidence": avg_confidence,
            "sources": unique_sources[:10],
            "individual_results": results
        }
        
        logger.info(f"\n✅ RepoAgent completed (avg confidence: {avg_confidence:.0%})")
        
        return state
    
    def _combine_answers(self, results: List[Dict]) -> str:
        """Combine multiple query results into a coherent response."""
        parts = []
        
        for result in results:
            if result["confidence"] > 0.3:  # Only include confident answers
                parts.append(f"**Q: {result['query']}**\n{result['answer']}")
        
        return "\n\n---\n\n".join(parts)
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Direct query method for standalone usage.
        
        Args:
            question: Natural language question about the codebase
            
        Returns:
            Dict with answer, confidence, sources
        """
        self._ensure_initialized()
        return self._engine.query(question, verbose=True)
    
    def quick_answer(self, question: str) -> str:
        """
        Get just the answer text.
        
        Args:
            question: Natural language question
            
        Returns:
            Answer string
        """
        self._ensure_initialized()
        return self._engine.quick_answer(question)


# Global instance
repo_agent = RepoAgent()
"""
Query Expander - LLM-guided keyword mapping for improved retrieval.

Uses LLM to map user's query vocabulary to indexed keywords,
improving both keyword search and vector search accuracy.
"""

import logging
import os
from typing import List, Dict, Tuple, Optional
from groq import Groq

logger = logging.getLogger(__name__)


class QueryExpander:
    """
    Expands user queries by mapping to indexed keywords using LLM.
    
    Benefits:
    1. Bridges vocabulary gap (user says "login", index has "authentication")
    2. Improves vector search by anchoring embeddings to indexed terms
    3. Enables keyword search to find relevant files
    
    Flow:
    Query → LLM picks relevant keywords → Expanded query + Matched keywords
    """
    
    EXPANSION_PROMPT = '''You are a code search assistant. Given a user query about a codebase, 
select the MOST RELEVANT keywords from the provided list that would help find the answer.

User Query: "{query}"

Available Keywords (from codebase index):
{keywords}

Instructions:
1. Select 3-8 keywords that are MOST relevant to answering this query
2. Include synonyms and related concepts (e.g., "login" → select "authentication", "jwt", "password")
3. Prefer specific technical terms over generic ones
4. Only select keywords from the provided list

Return ONLY a comma-separated list of selected keywords, nothing else.
Example output: jwt, authentication, verify_password, token'''

    def __init__(self, groq_api_key: Optional[str] = None):
        """Initialize with Groq client."""
        self.api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found")
        self.client = Groq(api_key=self.api_key)
        
        # Cache for keyword list (populated from retriever)
        self._all_keywords: List[str] = []
        self._all_functions: List[str] = []
        self._all_files: List[str] = []
    
    def set_indexed_terms(
        self, 
        keywords: List[str], 
        functions: List[str], 
        files: List[str]
    ):
        """
        Set the indexed terms from keyword retriever.
        
        Args:
            keywords: List of indexed keywords
            functions: List of indexed function names
            files: List of indexed file names
        """
        self._all_keywords = list(keywords)
        self._all_functions = list(functions)
        self._all_files = list(files)
        logger.info(f"📚 QueryExpander loaded: {len(keywords)} keywords, "
                    f"{len(functions)} functions, {len(files)} files")
    
    def expand_query(self, query: str) -> Dict[str, any]:
        """
        Expand query using LLM to map to indexed keywords.
        
        Args:
            query: User's original query
            
        Returns:
            Dict with:
                - expanded_query: Original query + relevant keywords
                - matched_keywords: List of matched keywords for keyword search
                - matched_functions: List of matched function names
                - matched_files: List of matched file names
        """
        if not self._all_keywords:
            logger.warning("No indexed terms loaded, returning original query")
            return {
                "expanded_query": query,
                "matched_keywords": [],
                "matched_functions": [],
                "matched_files": []
            }
        
        try:
            # Combine all indexed terms for LLM to pick from
            # Limit to avoid token overflow
            all_terms = (
                self._all_keywords[:] + 
                self._all_functions[:] + 
                self._all_files[:]
            )
            terms_str = ", ".join(all_terms)
            
            prompt = self.EXPANSION_PROMPT.format(
                query=query,
                keywords=terms_str
            )
            
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",  # Fast and cheap
                messages=[
                    {"role": "system", "content": "Select relevant keywords. Return only comma-separated list."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=150
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Parse selected keywords
            selected = [k.strip().lower() for k in result_text.split(",") if k.strip()]
            
            # Categorize selected terms
            matched_keywords = [k for k in selected if k in self._all_keywords]
            matched_functions = [k for k in selected if k in self._all_functions]
            matched_files = [k for k in selected if k in self._all_files]
            
            # Build expanded query for vector search
            expansion_terms = " ".join(selected[:8])  # Limit expansion
            expanded_query = f"{query} {expansion_terms}"
            
            logger.info(f"🔄 Query expansion: {len(selected)} terms selected")
            logger.info(f"   Keywords: {matched_keywords}")
            logger.info(f"   Functions: {matched_functions}")
            logger.info(f"   Files: {matched_files}")
            
            return {
                "expanded_query": expanded_query,
                "matched_keywords": matched_keywords,
                "matched_functions": matched_functions,
                "matched_files": matched_files,
                "all_selected": selected
            }
            
        except Exception as e:
            logger.error(f"Query expansion error: {e}")
            return {
                "expanded_query": query,
                "matched_keywords": [],
                "matched_functions": [],
                "matched_files": []
            }
    
    def expand_for_vector_search(self, query: str) -> str:
        """
        Get expanded query optimized for vector search.
        
        Args:
            query: Original query
            
        Returns:
            Expanded query string with relevant keywords appended
        """
        result = self.expand_query(query)
        return result["expanded_query"]
    
    def get_matched_keywords(self, query: str) -> Tuple[List[str], List[str], List[str]]:
        """
        Get matched keywords, functions, and files for keyword search.
        
        Args:
            query: Original query
            
        Returns:
            Tuple of (keywords, functions, files)
        """
        result = self.expand_query(query)
        return (
            result["matched_keywords"],
            result["matched_functions"],
            result["matched_files"]
        )

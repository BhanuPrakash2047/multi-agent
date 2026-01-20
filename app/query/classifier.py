"""
Query Classifier - Determines query type and extracts entities.
Uses LLM for intelligent classification.
"""

import json
import logging
from typing import Dict, List, Optional, Tuple
from groq import Groq
import os

logger = logging.getLogger(__name__)


class QueryClassifier:
    """
    Classifies codebase queries into types and extracts relevant entities.
    
    Query Types:
    - structural: About file/folder structure
    - dependency: About what uses/calls what
    - semantic: About behavior/logic  
    - cross_cutting: About patterns across codebase
    - architectural: About overall design
    - comparison: Comparing components
    - locator: Finding specific code
    """
    
    QUERY_TYPES = [
        "structural",
        "dependency", 
        "semantic",
        "cross_cutting",
        "architectural",
        "comparison",
        "locator"
    ]
    
    CLASSIFICATION_PROMPT = '''Classify this codebase query into exactly ONE category.

Query: "{query}"

Categories:
- structural: About file/folder structure ("what files are in X", "list all files", "show folder structure")
- dependency: About what uses/calls what ("what calls X", "dependencies of X", "what imports X")
- semantic: About behavior/logic/how things work ("how does X work", "explain X", "what does X do")
- cross_cutting: About patterns across entire codebase ("where is logging used", "all files using config")
- architectural: About overall design ("what's the architecture", "system design", "main components")
- comparison: Comparing two or more components ("difference between X and Y", "X vs Y")
- locator: Finding where specific code is defined ("where is X defined", "find function X")

Return ONLY valid JSON with this exact structure:
{{"category": "<one of the categories>", "entities": ["<extracted file/folder/function names>"], "intent": "<what user wants to know>"}}

Examples:
- "How does the orchestrator work?" → {{"category": "semantic", "entities": ["orchestrator"], "intent": "understand orchestrator behavior"}}
- "What files depend on config.py?" → {{"category": "dependency", "entities": ["config.py"], "intent": "find files that depend on config"}}
- "What's the overall architecture?" → {{"category": "architectural", "entities": [], "intent": "understand system architecture"}}

Now classify:'''

    def __init__(self, groq_api_key: Optional[str] = None):
        """Initialize classifier with Groq client."""
        self.api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found")
        self.client = Groq(api_key=self.api_key)
        
    def classify(self, query: str) -> Dict:
        """
        Classify a query into type with extracted entities.
        
        Args:
            query: User's natural language query
            
        Returns:
            Dict with keys: category, entities, intent
        """
        try:
            prompt = self.CLASSIFICATION_PROMPT.format(query=query)
            
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": "You are a query classifier. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=200
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Parse JSON from response
            # Handle potential markdown code blocks
            if "```" in result_text:
                result_text = result_text.split("```")[1]
                if result_text.startswith("json"):
                    result_text = result_text[4:]
                result_text = result_text.strip()
            
            result = json.loads(result_text)
            
            # Validate category
            if result.get("category") not in self.QUERY_TYPES:
                result["category"] = "semantic"  # Default fallback
                
            logger.info(f"Query classified: {result['category']} | Entities: {result.get('entities', [])}")
            return result
            
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse classification response: {e}")
            return self._fallback_classify(query)
        except Exception as e:
            logger.error(f"Classification error: {e}")
            return self._fallback_classify(query)
    
    def _fallback_classify(self, query: str) -> Dict:
        """Rule-based fallback classification."""
        query_lower = query.lower()
        
        # Keyword-based rules
        if any(w in query_lower for w in ["architecture", "design", "overview", "structure of repo", "main components"]):
            category = "architectural"
        elif any(w in query_lower for w in ["depend", "import", "call", "use", "require"]):
            category = "dependency"
        elif any(w in query_lower for w in ["where is", "find", "locate", "defined"]):
            category = "locator"
        elif any(w in query_lower for w in ["vs", "versus", "difference", "compare", "between"]):
            category = "comparison"
        elif any(w in query_lower for w in ["all files", "every", "across", "everywhere"]):
            category = "cross_cutting"
        elif any(w in query_lower for w in ["what files", "list", "show files", "folders in"]):
            category = "structural"
        else:
            category = "semantic"
            
        # Extract potential entities (simple heuristic)
        entities = []
        words = query.split()
        for word in words:
            if ".py" in word or "_" in word or word[0].isupper():
                entities.append(word.strip("?,.'\""))
                
        return {
            "category": category,
            "entities": entities,
            "intent": f"understand {' '.join(entities) if entities else 'the codebase'}"
        }


# Singleton instance
_classifier = None

def get_classifier() -> QueryClassifier:
    """Get or create classifier singleton."""
    global _classifier
    if _classifier is None:
        _classifier = QueryClassifier()
    return _classifier

"""
Answer Synthesizer - Generates answers using LLM with retrieved context.
"""

import logging
from typing import Dict, Optional
from groq import Groq
import os

logger = logging.getLogger(__name__)


class AnswerSynthesizer:
    """
    Synthesizes answers from context using LLM.
    
    Features:
    - Query-type aware prompting
    - Citation of sources
    - Confidence scoring
    """
    
    SYSTEM_PROMPT = """You are an expert codebase analyst. Answer questions about the codebase using ONLY the provided context.

Rules:
1. Base your answer ONLY on the provided context
2. Cite specific files when referencing code (e.g., "In `orchestrator.py`...")
3. If the user asks for a function/class with a typo, search context for similar names and provide that information
4. When explaining functions, include their execution flow, parameters, and typical use cases
5. If information is not in the context, say "Based on the available information, I cannot determine..."
6. Be precise and technical
7. Structure complex answers with headers and bullet points
8. For "how does X work" questions, explain the flow step by step
9. IMPORTANT: If a specific function name is requested, look for functions with similar names (accounting for typos/abbreviations)"""

    ANSWER_TEMPLATE = '''Based on the following codebase context, answer the user's question.

## Question
{query}

## Query Type
{query_type}

## Codebase Context
{context}

## Special Instructions for This Query
- The context includes function execution flows with steps and latency information
- If a function is mentioned in the "Function Details:" section, provide specific information about its execution flow
- Look for functions with similar names to what the user asked for (handling typos)
- Include the execution steps, whether it's async/sync, and typical latency when available

## Answer'''

    def __init__(self, groq_api_key: Optional[str] = None):
        """Initialize synthesizer with Groq client."""
        self.api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found")
        self.client = Groq(api_key=self.api_key)
    
    def synthesize(
        self,
        query: str,
        context: str,
        query_classification: Dict,
        model: str = "llama-3.3-70b-versatile"
    ) -> Dict:
        """
        Generate answer from context.
        
        Args:
            query: User's original question
            context: Formatted context string
            query_classification: Query classification result
            model: LLM model to use
            
        Returns:
            Dict with answer, confidence, sources
        """
        try:
            query_type = query_classification.get("category", "semantic")
            entities = query_classification.get("entities", [])
            
            prompt = self.ANSWER_TEMPLATE.format(
                query=query,
                query_type=query_type,
                context=context
            )
            
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=2000
            )
            
            answer = response.choices[0].message.content.strip()
            
            # Extract mentioned files for sources
            sources = self._extract_sources(answer, context)
            
            # Calculate confidence based on context match
            confidence = self._calculate_confidence(query, context, answer, entities)
            
            return {
                "answer": answer,
                "confidence": confidence,
                "sources": sources,
                "query_type": query_type,
                "model": model
            }
            
        except Exception as e:
            logger.error(f"Synthesis error: {e}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "confidence": 0.0,
                "sources": [],
                "query_type": query_classification.get("category", "unknown"),
                "model": model
            }
    
    def _extract_sources(self, answer: str, context: str) -> list:
        """Extract file references from answer."""
        import re
        
        # Find backtick-quoted file references
        file_pattern = r'`([^`]+\.py)`'
        matches = re.findall(file_pattern, answer)
        
        # Also find references in context that appear in answer
        context_files = re.findall(r'File: ([^\n]+)', context)
        
        sources = list(set(matches))
        
        # Add context files that are mentioned
        for cf in context_files:
            cf_clean = cf.strip('`')
            if cf_clean in answer and cf_clean not in sources:
                sources.append(cf_clean)
        
        return sources[:10]
    
    def _calculate_confidence(
        self,
        query: str,
        context: str,
        answer: str,
        entities: list
    ) -> float:
        """
        Calculate confidence score for the answer.
        
        Factors:
        - Entity coverage: Are query entities found in context?
        - Answer length: Very short answers might indicate missing info
        - Hedging language: "I cannot determine" reduces confidence
        """
        score = 0.7  # Base confidence
        
        # Check entity coverage
        if entities:
            found = sum(1 for e in entities if e.lower() in context.lower())
            entity_coverage = found / len(entities)
            score += 0.15 * entity_coverage
        else:
            score += 0.1
        
        # Check for hedging language
        hedging_phrases = [
            "cannot determine",
            "not in the context",
            "no information",
            "unclear",
            "not available"
        ]
        if any(phrase in answer.lower() for phrase in hedging_phrases):
            score -= 0.2
        
        # Answer quality indicators
        if len(answer) > 200:
            score += 0.05
        if "`" in answer:  # Contains code references
            score += 0.05
        
        return max(0.1, min(0.95, score))
    
    def format_response(self, result: Dict) -> str:
        """Format result as user-friendly response."""
        lines = [result["answer"]]
        
        if result.get("sources"):
            lines.append("\n---")
            lines.append("**Sources:** " + ", ".join(f"`{s}`" for s in result["sources"]))
        
        lines.append(f"\n*Confidence: {result['confidence']:.0%}*")
        
        return "\n".join(lines)

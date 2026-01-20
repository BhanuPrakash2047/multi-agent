# app/utils/validator.py
from typing import Dict, Tuple
from langchain_core.prompts import ChatPromptTemplate
from app.config import settings
from app.models.state import GlobalState
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq

class ResponseValidator:
    """
    Validates and segregates responses from multiple agents
    Determines if research agent needs to be re-run
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.MODEL_NAME,
            temperature=0
        )
        
        self.segregation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a response formatter. Organize and present the combined response clearly.

Original Query: {query}

Agent Responses:
{agent_responses}

FORMAT THE RESPONSE AS:

## ANSWER
[Direct, concise answer to the query - 2-3 sentences max]

## KEY FINDINGS
[Structured information organized in logical sections with bullet points]
- Use bullet points for lists
- Use sub-sections if needed (e.g., "Technical Skills", "Soft Skills")
- Keep information concise but complete

## ANALYSIS & INSIGHTS
[Research analysis, comparisons, or evaluations if available]
- Highlight important conclusions
- Compare/contrast if relevant
- State recommendations if applicable

---

IMPORTANT RULES:
1. Combine information from all sources, eliminating redundancy
2. Structure clearly with sections and sub-sections
3. Use bullet points and numbered lists for readability
4. Keep each point concise but complete
5. Prioritize internal documents over web search
6. If contradictions exist, prioritize internal documents
7. Total response should be clear and skimmable
8. Use professional tone
9. Include confidence note at the end
10. Avoid verbose explanations - be direct"""),
            ("human", "Format the combined response following the structure above:")
        ])
        
        self.validation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a response quality validator. Evaluate if the combined response 
adequately answers the user's query.

Original Query: {query}

Combined Response:
{response}

Evaluate:
1. Completeness - Does it fully answer the query?
2. Coherence - Is it well-structured?
3. Relevance - Is it on-topic?

Respond with:
- "VALID" if the response is satisfactory
- "NEEDS_RESEARCH: <specific missing aspects>" if research agent should be re-run

Be specific about what's missing if validation fails."""),
            ("human", "Is this response adequate?")
        ])
    
    def segregate_responses(self, state: GlobalState) -> str:
        """
        Segregate and clearly structure responses from different sources using LLM formatting.
        Prioritizes internal documents over web search to avoid information contamination.
        
        Returns:
            Clearly formatted response string with ANSWER, KEY FINDINGS, and ANALYSIS sections
        """
        query = state["originalQuery"]
        
        # Build agent responses summary
        agent_responses_parts = []
        
        if state["ragAgent"]["isCompleted"] and state["ragAgent"]["result"]:
            agent_responses_parts.append(f"INTERNAL DOCUMENTS & DATA:\n{state['ragAgent']['result']}\n(Confidence: {state['ragAgent']['confidence']:.2%})\n")
        
        if state["researchAgent"]["isCompleted"] and state["researchAgent"]["result"]:
            agent_responses_parts.append(f"RESEARCH ANALYSIS:\n{state['researchAgent']['result']}\n(Confidence: {state['researchAgent']['confidence']:.2%})\n")
        
        if state["webSearchTool"]["isCompleted"] and state["webSearchTool"]["result"]:
            agent_responses_parts.append(f"WEB SEARCH RESULTS:\n{state['webSearchTool']['result']}\n(Confidence: {state['webSearchTool']['confidence']:.2%})\n")
        
        if state["repoAgent"]["isCompleted"] and state["repoAgent"]["result"]:
            if "Coming soon" not in state["repoAgent"]["result"]:
                agent_responses_parts.append(f"REPOSITORY INFORMATION:\n{state['repoAgent']['result']}\n(Confidence: {state['repoAgent']['confidence']:.2%})\n")
        
        if not agent_responses_parts:
            return "No results found from any agent."
        
        agent_responses = "\n".join(agent_responses_parts)
        
        # Use LLM to format the combined response
        prompt = self.segregation_prompt.format_messages(
            query=query,
            agent_responses=agent_responses
        )
        
        response = self.llm.invoke(prompt)
        formatted_response = response.content.strip()
        
        # Add confidence summary at the end
        overall_confidence = self.calculate_overall_confidence(state)
        confidence_note = f"\n---\n**Overall Confidence:** {overall_confidence:.2%}"
        
        return formatted_response + confidence_note
    
    def validate_response(
        self, 
        state: GlobalState,
        segregated_response: str
    ) -> Tuple[bool, str]:
        """
        Validate if the response is satisfactory.
        Prioritizes internal documents - if they exist and have good confidence, validation passes.
        
        Returns:
            (is_valid, missing_info)
        """
        query = state["originalQuery"]
        
        # Check if research agent was already called twice
        if state["researchAgent"]["isSecondCall"]:
            # Don't validate again after second research call
            return True, ""
        
        # If we have strong internal documents, trust them
        if state["ragAgent"]["isCompleted"] and state["ragAgent"]["result"]:
            rag_confidence = state["ragAgent"]["confidence"]
            # If internal docs have confidence > 0.7, consider it valid
            if rag_confidence > 0.7:
                return True, ""
        
        # Validate using LLM only if internal docs are weak or missing
        prompt = self.validation_prompt.format_messages(
            query=query,
            response=segregated_response
        )
        
        response = self.llm.invoke(prompt)
        validation_result = response.content.strip()
        
        if validation_result.startswith("VALID"):
            return True, ""
        elif validation_result.startswith("NEEDS_RESEARCH"):
            # Extract missing info
            parts = validation_result.split(":", 1)
            missing_info = parts[1].strip() if len(parts) > 1 else "Additional research needed"
            return False, missing_info
        else:
            # Default to valid if unclear
            return True, ""
    
    def calculate_overall_confidence(self, state: GlobalState) -> float:
        """Calculate overall confidence from all agents"""
        confidences = []
        weights = []
        
        if state["ragAgent"]["isCompleted"]:
            confidences.append(state["ragAgent"]["confidence"])
            weights.append(2.5)  # Higher weight for internal docs
        
        if state["webSearchTool"]["isCompleted"]:
            confidences.append(state["webSearchTool"]["confidence"])
            weights.append(1.0)
        
        if state["researchAgent"]["isCompleted"]:
            confidences.append(state["researchAgent"]["confidence"])
            weights.append(1.2)
        
        if state["repoAgent"]["isCompleted"] and state["repoAgent"]["confidence"] > 0:
            confidences.append(state["repoAgent"]["confidence"])
            weights.append(1.0)
        
        if not confidences:
            return 0.0
        
        # Weighted average
        weighted_sum = sum(c * w for c, w in zip(confidences, weights))
        total_weight = sum(weights)
        
        return weighted_sum / total_weight

# Global instance
validator = ResponseValidator()
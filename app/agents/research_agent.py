# app/agents/research_agent.py
from typing import List, Dict, Optional, Tuple
from app.config import settings
from app.models.state import GlobalState
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq

class ResearchAgent:
    """
    Research agent with reflection pattern
    - Uses reflection/criticism to improve responses
    - Can be called twice: initially and after validation failure
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.MODEL_NAME,
            temperature=0.3
        )
        
        self.research_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a research analyst. Analyze and synthesize information concisely.

RULES:
1. Use ONLY information provided in the context
2. Keep analysis concise but complete - no unnecessary explanations
3. DO NOT invent or hallucinate any data
4. Organize findings clearly with brief sections
5. Use bullet points where appropriate

FORMAT:
- Start with direct answer to the query
- Include key findings from the data
- Provide brief analysis/comparison
- End with conclusion/recommendation if applicable

Do NOT include:
- Long explanations about limitations (only mention if critical)
- Hypothetical scenarios
- Alternative approaches or future research suggestions
- Multiple sources discussion
- Theory or methodology explanations

Available context:
{context}

Query: {query}

Provide concise analysis using only the above context:"""),
            ("human", "{query}")
        ])
        
        self.critique_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a critical reviewer. Evaluate the answer briefly for:

1. Answers the query directly? 
2. All key facts included?
3. Concise (not verbose)?
4. Any unnecessary explanations or padding?

Be brief in critique. Rate: GOOD / NEEDS REVISION"""),
            ("human", "Query: {query}\n\nAnswer:\n{answer}\n\nBrief critique:")
        ])
        
        self.revision_prompt = ChatPromptTemplate.from_messages([
            ("system", """Revise the answer to be more concise while keeping ALL key information.

Guidelines:
- Remove verbose explanations and padding
- Keep facts and data intact
- Use bullet points for clarity
- Be direct and specific
- Don't add new info, just tighten existing

Available context:
{context}"""),
            ("human", "Query: {query}\n\nPrevious answer:\n{previous_answer}\n\nCritique:\n{critique}\n\nProvide tightened answer:")
        ])
    
    def _detect_hallucination(self, answer: str, context: str) -> Tuple[bool, str]:
        """
        Detect if the answer contains hallucinated/fabricated data.
        
        Returns:
            (is_hallucinated, reason)
        """
        # Red flags for hallucination
        hallucination_phrases = [
            "hypothetical scenario",
            "hypothetical data",
            "let's assume",
            "in a typical",
            "for example, if",
            "imagine we had",
            "suppose we",
            "fictional",
            "invented"
        ]
        
        answer_lower = answer.lower()
        
        # Check for explicit hallucination markers
        for phrase in hallucination_phrases:
            if phrase in answer_lower:
                return True, f"Found phrase: '{phrase}' indicating fabricated content"
        
        # Check if context is minimal but answer is detailed with specific data
        context_has_employee_data = "employee" in context.lower() and any(
            term in context.lower() for term in ["name", "age", "leave", "record"]
        )
        
        # If context doesn't mention employees but answer lists specific employees
        if not context_has_employee_data:
            has_employee_table = (
                "| employee" in answer_lower or 
                "employee id" in answer_lower or
                "john" in answer_lower or "sarah" in answer_lower or
                "| name |" in answer_lower
            )
            if has_employee_table:
                return True, "Answer contains specific employee data not found in context"
        
        return False, ""
    
    def execute(
        self, 
        state: GlobalState, 
        subqueries: List[str],
        additional_context: Optional[str] = None
    ) -> GlobalState:
        """
        Execute research agent with reflection pattern
        
        Args:
            state: Global state
            subqueries: Sub-queries assigned to research
            additional_context: Additional context from other agents (for second call)
            
        Returns:
            Updated state
        """
        is_second_call = state["researchAgent"]["isSecondCall"]
        missing_info = state["researchAgent"]["missingInfo"]
        conversation_context = state.get("conversationContext", "")
        
        # Gather all available context
        context_parts = []
        
        if additional_context:
            context_parts.append(additional_context)
        
        # Add context from other agents if available
        if state["ragAgent"]["result"]:
            context_parts.append(f"[RAG Agent Result]\n{state['ragAgent']['result']}")
        
        if state["webSearchTool"]["result"]:
            context_parts.append(f"[Web Search Result]\n{state['webSearchTool']['result']}")
        
        context = "\n\n".join(context_parts) if context_parts else "No additional context available"
        
        # Combine all subqueries
        combined_query = " ".join(subqueries)
        
        # Initial research with conversation context
        initial_answer = self._generate_research_answer(
            combined_query, 
            context, 
            missing_info if is_second_call else "",
            conversation_context
        )
        
        # Reflection loop
        current_answer = initial_answer
        
        for iteration in range(settings.MAX_REFLECTION_ITERATIONS):
            # CRITICAL: Detect hallucination before continuing
            is_hallucinated, hallucination_reason = self._detect_hallucination(current_answer, context)
            # if is_hallucinated:
            #     print(f"⚠️  Hallucination detected: {hallucination_reason}")
            #     # Reject hallucinated answer
            #     state["researchAgent"] = {
            #         "isCompleted": True,
            #         "result": f"Unable to provide analysis: The data needed to answer this query is not available in the provided context. {hallucination_reason}",
            #         "confidence": 0.1,  # Very low confidence for hallucinated content
            #         "missingInfo": "",
            #         "isSecondCall": is_second_call
            #     }
            #     return state
            
            # Get critique
            critique = self._critique_answer(combined_query, current_answer)
            
            # Check if critique suggests improvements
            if "excellent" in critique.lower() or "no major issues" in critique.lower():
                break
            
            # Revise based on critique
            current_answer = self._revise_answer(
                combined_query, 
                current_answer, 
                critique, 
                context
            )
        
        # Final hallucination check
        is_hallucinated, hallucination_reason = self._detect_hallucination(current_answer, context)
        # if is_hallucinated:
        #     print(f"⚠️  Hallucination detected in final answer: {hallucination_reason}")
        #     state["researchAgent"] = {
        #         "isCompleted": True,
        #         "result": f"Unable to provide analysis: The data needed to answer this query is not available in the provided context.",
        #         "confidence": 0.1,
        #         "missingInfo": "",
        #         "isSecondCall": is_second_call
        #     }
        #     return state
        
        # Calculate confidence
        confidence = self._calculate_confidence(current_answer, context)
        
        # Update state
        state["researchAgent"] = {
            "isCompleted": True,
            "result": current_answer,
            "confidence": confidence,
            "missingInfo": "",
            "isSecondCall": is_second_call
        }
        
        return state
    
    def _generate_research_answer(
        self, 
        query: str, 
        context: str, 
        missing_info: str,
        conversation_context: str = ""
    ) -> str:
        """Generate initial research answer with conversation context"""
        prompt = self.research_prompt.format_messages(
            query=query,
            context=context,
            missing_info=missing_info if missing_info else "No specific focus areas",
            conversation_context=conversation_context if conversation_context else "No previous conversation"
        )
        
        response = self.llm.invoke(prompt)
        return response.content
    
    def _critique_answer(self, query: str, answer: str) -> str:
        """Critique the answer"""
        prompt = self.critique_prompt.format_messages(
            query=query,
            answer=answer
        )
        
        response = self.llm.invoke(prompt)
        return response.content
    
    def _revise_answer(
        self, 
        query: str, 
        previous_answer: str, 
        critique: str, 
        context: str
    ) -> str:
        """Revise answer based on critique"""
        prompt = self.revision_prompt.format_messages(
            query=query,
            previous_answer=previous_answer,
            critique=critique,
            context=context
        )
        
        response = self.llm.invoke(prompt)
        return response.content
    
    def _calculate_confidence(self, answer: str, context: str) -> float:
        """Calculate confidence score"""
        # Simple heuristic based on answer length and context availability
        has_context = len(context) > 100
        is_detailed = len(answer) > 200
        
        if has_context and is_detailed:
            return 0.85
        elif has_context or is_detailed:
            return 0.7
        else:
            return 0.5

# Global instance
research_agent = ResearchAgent()
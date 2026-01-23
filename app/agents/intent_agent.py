# app/agents/intent_agent.py
from typing import List, Dict
from langchain_core.prompts import ChatPromptTemplate
from app.config import settings
from app.models.state import GlobalState
from app.utils.role_detector import role_detector
import json
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq



class IntentAgent:
    """
    Intent agent that breaks complex queries into manageable sub-queries
    and assigns appropriate agents to each sub-query
    """
    
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.MODEL_NAME,
            temperature=0
        )
        
        self.decomposition_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query decomposition expert. Break down complex queries into simple, 
manageable sub-queries that can be handled by specialized agents.
Important Note:- always try to use rag agent(in some cases you may dont know about it)
CRITICAL INSTRUCTION: If a query asks for BOTH data retrieval AND analysis, you MUST create TWO separate subqueries:
1. First subquery: Data retrieval (for rag_agent)
2. Second subquery: Analysis/evaluation (for research_agent)

Example:
Query: "What is the salary of Aadhya Patel and is it competitive?"
MUST decompose to:
[
  {{"query": "What is the salary of Aadhya Patel?", "agent": "rag_agent"}},
  {{"query": "Is the salary of Aadhya Patel competitive?", "agent": "research_agent"}}
]

DO NOT combine them into one query!

Available agents:
1. rag_agent - Retrieves information from internal company documents (HR, Financial, Marketing, Research, Managers, Administration departments)
2. web_search - Searches the internet for current information
3. research_agent - Performs deep analysis, synthesis, and comparison of EXISTING information from multiple sources
4. repo_agent - Accesses code repositories for code-related queries(not yet implemented but soon)

NEVER route these to research_agent:
- Queries asking for specific records/data: "Get names of...", "List employees with...", "Show me records..."
- Structured data retrieval: "Extract data about...", "Get the list of..."
- If rag_agent cannot find data, research_agent CANNOT invent it

ONLY use research_agent for:
- Analysis: "Analyze if...", "What does this mean...", "Is this appropriate..."
- Synthesis: "Combine information to understand...", "Synthesize findings..."
- Comparison: "Compare X with Y", "How do they differ..."
- Insights: "What are the implications...", "What patterns exist..."

Guidelines:
- For structured data queries (names, lists, records, salary, department) -> rag_agent ONLY
- For analysis/evaluation/assessment -> research_agent (using data from rag_agent results)
- For internal company info -> rag_agent
- For external/current data -> web_search
- For code-related queries -> repo_agent

RETURN FORMAT: Return ONLY valid JSON array. No markdown, no explanation.
[
  {{"query": "sub-query text", "agent": "agent_name"}},
  {{"query": "another sub-query", "agent": "agent_name"}}
]

EXAMPLES:

Example 1 - Simple data retrieval:
Query: "Get names of employees who took more than 10 days leave"
Response:
[
  {{"query": "Get names of employees who took more than 10 days leave", "agent": "rag_agent"}}
]

Example 2 - Data + Analysis (MUST be TWO queries):
Query: "What is the salary of Aadhya Patel and is it appropriate?"
Response:
[
  {{"query": "What is the salary and designation of Aadhya Patel?", "agent": "rag_agent"}},
  {{"query": "Is the salary given to Aadhya Patel appropriate for their designation?", "agent": "research_agent"}}
]

Example 3 - Multiple agents:
Query: "What's our hiring process and how does it compare to industry standards?"
Response:
[
  {{"query": "What is our company's hiring process?", "agent": "rag_agent"}},
  {{"query": "What are current industry standard hiring processes?", "agent": "web_search"}},
  {{"query": "Compare our hiring process with industry standards", "agent": "research_agent"}}
]"""),
            ("human", "Query: {query}\n\nContext from previous conversation:\n{context}\n\nReturn ONLY JSON array, no explanation:")
        ])
    
    def decompose_query(
        self, 
        state: GlobalState,
        conversation_context: str = ""
    ) -> GlobalState:
        """
        Decompose query into sub-queries and assign agents
        
        Args:
            state: Global state
            conversation_context: Previous conversation for context (uses state['conversationContext'] if not provided)
            
        Returns:
            Updated state with sub-queries and agents
        """
        query = state["originalQuery"]
        
        # Use conversation context from state if not explicitly provided
        if not conversation_context:
            conversation_context = state.get("conversationContext", "")
        
        try:
            # Get decomposition from LLM
            prompt = self.decomposition_prompt.format_messages(
                query=query,
                context=conversation_context if conversation_context else "No previous context"
            )
            
            print(f"📋 Intent Agent: Decomposing query...")
            
            response = self.llm.invoke(prompt)
            content = response.content.strip()
            
            print(f"DEBUG: LLM Response: {content[:200]}")
            
            # Parse JSON - handle multiple formats
            if content.startswith("```"):
                # Extract content between ``` markers
                parts = content.split("```")
                content = parts[1] if len(parts) > 1 else content
                
                # Remove json language identifier if present
                if content.strip().startswith("json"):
                    content = content.strip()[4:].strip()
            
            # Remove any leading/trailing whitespace
            content = content.strip()
            
            print(f"DEBUG: Cleaned content: {content[:200]}")
            
            # Parse JSON
            subqueries = json.loads(content)
            
            # Ensure it's a list
            if not isinstance(subqueries, list):
                raise ValueError(f"Expected list, got {type(subqueries)}")
            
            # Validate structure
            for sq in subqueries:
                if not isinstance(sq, dict) or "query" not in sq or "agent" not in sq:
                    raise ValueError(f"Invalid subquery structure: {sq}")
            
            # Extract unique agents
            agents_to_use = list(set([sq["agent"] for sq in subqueries]))
            
            # Detect required roles using LLM
            required_roles = role_detector.detect_required_roles(query)
            
            print(f"DEBUG: Parsed {len(subqueries)} subqueries with agents: {agents_to_use}")
            
            # Update state
            state["subqueries"] = subqueries
            state["agentsToUse"] = agents_to_use
            state["rolesRequired"] = required_roles
            
            return state
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON parse error in query decomposition: {str(e)}")
            print(f"Raw content: {content}")
            
            # Fallback: treat as single query for rag_agent
            state["subqueries"] = [
                {"query": query, "agent": "rag_agent"}
            ]
            state["agentsToUse"] = ["rag_agent"]
            state["rolesRequired"] = role_detector.detect_required_roles(query)
            
            return state
        
        except Exception as e:
            print(f"❌ Error in query decomposition: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # Fallback: treat as single query for rag_agent
            state["subqueries"] = [
                {"query": query, "agent": "rag_agent"}
            ]
            state["agentsToUse"] = ["rag_agent"]
            state["rolesRequired"] = role_detector.detect_required_roles(query)
            
            return state
    
    def should_use_agent(self, agent_name: str, state: GlobalState) -> bool:
        """Check if an agent should be used based on sub-queries"""
        return agent_name in state["agentsToUse"]
    
    def get_subqueries_for_agent(
        self, 
        agent_name: str, 
        state: GlobalState
    ) -> List[str]:
        """Get all sub-queries assigned to a specific agent"""
        return [
            sq["query"] 
            for sq in state["subqueries"] 
            if sq["agent"] == agent_name
        ]

# Global instance
intent_agent = IntentAgent()
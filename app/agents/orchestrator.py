# app/agents/orchestrator.py
from typing import Dict, Any
import asyncio
from concurrent.futures import ThreadPoolExecutor
from langgraph.graph import StateGraph, END
from app.models.state import GlobalState, create_initial_state
from app.models.memory import get_memory
from app.agents.intent_agent import intent_agent
from app.agents.rag_agent import rag_agent
from app.tools.web_search import web_search_tool
from app.agents.research_agent import research_agent
from app.agents.repo_agent import repo_agent
from app.utils.validator import validator

class ChatOrchestrator:
    """
    Main orchestrator using LangGraph
    Coordinates all agents in the multi-agent system
    """
    
    def __init__(self):
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
                                                
        workflow = StateGraph(GlobalState)
        
        # Add nodes
        workflow.add_node("intent_decomposition", self._intent_node)
        workflow.add_node("parallel_execution", self._parallel_execution_node)
        workflow.add_node("segregate_validate", self._segregate_validate_node)
        workflow.add_node("research_retry", self._research_retry_node)
        workflow.add_node("finalize", self._finalize_node)
        
        # Add edges
        workflow.set_entry_point("intent_decomposition")
        workflow.add_edge("intent_decomposition", "parallel_execution")
        
        # After parallel execution, check if research needs to be re-run with collected data
        workflow.add_conditional_edges(
            "parallel_execution",
            self._should_rerun_research_with_collected_data,
            {
                "rerun_research": "research_retry",
                "continue": "segregate_validate"
            }
        )
        
        workflow.add_edge("research_retry", "segregate_validate")
        
        # Conditional edge: if validation fails, retry research again
        workflow.add_conditional_edges(
            "segregate_validate",
            self._should_retry_research_on_validation_fail,
            {
                "retry": "research_retry",
                "finalize": "finalize"
            }
        )
        
        workflow.add_edge("finalize", END)
        app = workflow.compile()
        print(app.get_graph())       
        return app
    
    def _intent_node(self, state: GlobalState) -> GlobalState:
        """Intent decomposition node"""
        print("📋 Intent Agent: Decomposing query...")
        
        # Use conversation context already in state (loaded during initial state creation)
        context = state.get("conversationContext", "")
        
        # Decompose query
        state = intent_agent.decompose_query(state, context)
        
        print(f"   Sub-queries: {len(state['subqueries'])}")
        print(f"   Agents needed: {', '.join(state['agentsToUse'])}")
        
        return state
    
    def _parallel_execution_node(self, state: GlobalState) -> GlobalState:
        """Execute all agents in parallel"""
        print("🔄 Executing agents in parallel...")
        
        # Prepare tasks for parallel execution
        tasks = []
        
        # RAG Agent
        if "rag_agent" in state["agentsToUse"]:
            subqueries = intent_agent.get_subqueries_for_agent("rag_agent", state)
            tasks.append(("rag", subqueries))
        
        # Web Search Tool
        if "web_search" in state["agentsToUse"]:
            subqueries = intent_agent.get_subqueries_for_agent("web_search", state)
            tasks.append(("web_search", subqueries))
        
        # Research Agent
        if "research_agent" in state["agentsToUse"]:
            subqueries = intent_agent.get_subqueries_for_agent("research_agent", state)
            tasks.append(("research", subqueries))
        
        # Repo Agent
        if "repo_agent" in state["agentsToUse"]:
            subqueries = intent_agent.get_subqueries_for_agent("repo_agent", state)
            tasks.append(("repo", subqueries))
        
        # Execute in parallel using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = []
            
            for agent_type, subqueries in tasks:
                if agent_type == "rag":
                    future = executor.submit(rag_agent.execute, state, subqueries)
                elif agent_type == "web_search":
                    future = executor.submit(web_search_tool.execute, state, subqueries)
                elif agent_type == "research":
                    future = executor.submit(research_agent.execute, state, subqueries, None)
                elif agent_type == "repo":
                    future = executor.submit(repo_agent.execute, state, subqueries)
                
                futures.append((agent_type, future))
            
            # Collect results
            for agent_type, future in futures:
                try:
                    result_state = future.result()
                    # Update state with results from each agent
                    if agent_type == "rag":
                        state["ragAgent"] = result_state["ragAgent"]
                    elif agent_type == "web_search":
                        state["webSearchTool"] = result_state["webSearchTool"]
                    elif agent_type == "research":
                        state["researchAgent"] = result_state["researchAgent"]
                    elif agent_type == "repo":
                        state["repoAgent"] = result_state["repoAgent"]
                    
                    print(f"   ✓ {agent_type} completed")
                except Exception as e:
                    print(f"   ✗ {agent_type} failed: {str(e)}")
        
        return state
    
    def _segregate_validate_node(self, state: GlobalState) -> GlobalState:
        """Segregate and validate responses"""
        print("🔍 Segregating and validating responses...")
        
        # Segregate responses
        segregated = validator.segregate_responses(state)
        state["segregatedResults"] = segregated
        
        # Calculate overall confidence
        confidence = validator.calculate_overall_confidence(state)
        state["overallConfidence"] = confidence
        
        # Validate response
        is_valid, missing_info = validator.validate_response(state, segregated)
        state["validationPassed"] = is_valid
        
        if not is_valid:
            print(f"   ⚠️  Validation failed. Missing: {missing_info}")
            state["researchAgent"]["missingInfo"] = missing_info
        else:
            print(f"   ✓ Validation passed (confidence: {confidence:.2f})")
        
        return state
    
    def _should_rerun_research_with_collected_data(self, state: GlobalState) -> str:
        """
        After parallel execution, check if research agent should be re-run with collected data.
        This is needed when research agent was used alongside RAG/web search,
        as it needs the data from those agents to do proper analysis.
        """
        # Only rerun if research was assigned AND other data sources were used
        if "research_agent" not in state["agentsToUse"]:
            return "continue"
        
        has_external_sources = (
            ("rag_agent" in state["agentsToUse"] and state["ragAgent"].get("result")) or
            ("web_search" in state["agentsToUse"] and state["webSearchTool"].get("result"))
        )
        
        if has_external_sources and not state["researchAgent"].get("isSecondCall"):
            print("🔬 Research agent needs re-run with collected data...")
            return "rerun_research"
        
        return "continue"
    
    def _should_retry_research_on_validation_fail(self, state: GlobalState) -> str:
        """Decide if research agent should be retried due to validation failure"""
        # Only retry if validation failed and we haven't already done a second call
        if not state["validationPassed"] and not state["researchAgent"].get("isSecondCall"):
            print("⚠️  Validation failed - retrying research agent...")
            return "retry"
        return "finalize"
    
    def _research_retry_node(self, state: GlobalState) -> GlobalState:
        """Retry research agent with additional context from other agents"""
        print("🔬 Re-running research agent with collected data...")
        
        # Mark as second call
        state["researchAgent"]["isSecondCall"] = True
        
        # Prepare additional context from all agents
        context_parts = []
        
        # Include internal data from RAG
        if state["ragAgent"].get("result"):
            context_parts.append(f"[Internal Data from RAG]\n{state['ragAgent']['result']}")
        
        # Include external data from web search
        if state["webSearchTool"].get("result"):
            context_parts.append(f"[External Data from Web Search]\n{state['webSearchTool']['result']}")
        
        if not context_parts:
            print("   ⚠️  No additional context available for research agent")
            return state
        
        additional_context = "\n\n".join(context_parts)
        
        # Get research sub-queries
        subqueries = intent_agent.get_subqueries_for_agent("research_agent", state)
        if not subqueries:
            subqueries = [state["originalQuery"]]
        
        # Execute research agent again with all collected data
        state = research_agent.execute(state, subqueries, additional_context)
        
        print("   ✓ Research agent re-execution completed")
        
        return state
    
    def _finalize_node(self, state: GlobalState) -> GlobalState:
        """Finalize the response"""
        print("✅ Finalizing response...")
        
        # Add to conversation memory
        memory = get_memory(state["username"])
        memory.add_message("human", state["originalQuery"])
        memory.add_message("assistant", state["segregatedResults"])
        
        # Update conversation history in state
        state["conversationHistory"] = memory.get_messages()
        
        return state
    
    async def process_query(
        self, 
        username: str, 
        user_roles: list, 
        query: str
    ) -> Dict[str, Any]:
        """
        Process a user query through the multi-agent system
        
        Args:
            username: Username
            user_roles: User's roles/departments
            query: User's query
            
        Returns:
            Response dict with answer and metadata
        """
        print(f"\n{'='*60}")
        print(f"Processing query for {username}")
        print(f"Roles: {', '.join(user_roles)}")
        print(f"Query: {query}")
        print(f"{'='*60}\n")
        
        # Create initial state
        initial_state = create_initial_state(username, user_roles, query)
        
        # Run the graph
        final_state = await self.graph.ainvoke(initial_state)
        
        # Prepare response
        response = {
            "answer": final_state["segregatedResults"],
            "confidence": final_state["overallConfidence"],
            "validation_passed": final_state["validationPassed"],
            "agents_used": final_state["agentsToUse"],
            "subqueries": final_state["subqueries"],
            "forbidden_departments": final_state["ragAgent"].get("forbiddenDepartments", []),
            "conversation_history": final_state["conversationHistory"]
        }
        
        print(f"\n{'='*60}")
        print(f"✅ Query processed successfully")
        print(f"Confidence: {response['confidence']:.2f}")
        print(f"{'='*60}\n")
        
        return response

# Global instance
orchestrator = ChatOrchestrator()
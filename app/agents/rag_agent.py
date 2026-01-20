# app/agents/rag_agent.py
from typing import List, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from app.config import settings
from app.models.state import GlobalState
from app.rag.vector_store import vector_store
from app.utils.role_detector import role_detector
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq

import json

class RAGAgent:
    """
    RAG Agent with:
    - Multi-department vector stores
    - Role-based access control
    - CSV/structured data query support
    - Grounded refusal for queries requiring non-existent data
    """
    
    @staticmethod
    def _is_structured_data_query(query: str) -> bool:
        """
        Detect if query is asking for specific structured data records.
        These queries should NOT be answered with hallucinated data.
        """
        structured_keywords = [
            # Action verbs
            "get",
            "list",
            "show me",
            "show",
            "find",
            "retrieve",
            "extract",
            "search",
            # Record/Entity references
            "employee",
            "employees",
            "person",
            "people",
            "record",
            "records",
            "data",
            "information",
            # Field references
            "department",
            "name",
            "id",
            "salary",
            "works",
            "manager",
            "role",
            "location",
            "status",
            # Query structures
            "table",
            "entries with",
            "rows where",
            "who took",
            "which",
            "where",
            "of"
        ]
        
        query_lower = query.lower()
        
        # If query has multiple structured keywords, it's likely structured data
        keyword_count = sum(1 for kw in structured_keywords if kw in query_lower)
        
        return keyword_count >= 2
    
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.MODEL_NAME,
            temperature=0
        )
        
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions based on provided context.

Previous conversation context:
{conversation_context}

Context from internal documents:
{context}

Use the conversation context to understand the user's intent and provide more relevant answers.
Answer the user's question based ONLY on the provided context. 
If the context doesn't contain enough information, say so clearly.
Be precise and cite specific information from the context when possible."""),
            ("human", "{query}")
        ])
        
        # Prompt to check if query is relevant to CSV data
        self.csv_query_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a data analysis assistant with access to employee/operational CSV data.

CSV Summary:
{csv_summary}

CSV Data (JSON format):
{csv_data}

IMPORTANT INSTRUCTIONS:
- Analyze the CSV data provided above directly
- DO NOT write or suggest Python code
- DO NOT write or suggest SQL queries
- Simply analyze the data and answer the user's question directly
- For name lookups: Search the full_name field (case-insensitive)
- For department queries: Filter by the department field
- For aggregations: Count, sum, or calculate directly from the data
- Return the actual results/names/numbers from the data
- Be precise with numbers and dates
- Show the relevant data to support your answer
- Format results clearly (lists, tables, summaries as appropriate)"""),
            ("human", "{query}")
        ])
    
    def execute(self, state: GlobalState, subqueries: List[str]) -> GlobalState:
        """
        Execute RAG agent
        
        Args:
            state: Global state
            subqueries: Sub-queries assigned to this agent
            
        Returns:
            Updated state
        """
        user_roles = state["roles"]
        required_roles = state["rolesRequired"]
        
        # Check access
        accessible_roles, forbidden_roles = role_detector.get_accessible_roles(
            user_roles, required_roles
        )
        
        if not accessible_roles:
            # User has no access to any required departments
            state["ragAgent"] = {
                "isCompleted": True,
                "result": "Access Denied: You don't have permission to access the required departments for this query.",
                "confidence": 0.0,
                "forbiddenDepartments": forbidden_roles
            }
            return state
        
        # Query accessible departments
        all_results = []
        combined_context = []
        dept_sources = {}  # Track sources for clarity
        
        for query in subqueries:
            # Check if this is a structured data query requiring specific records
            if self._is_structured_data_query(query):
                # Try CSV data first
                print(f"DEBUG RAG: Structured query detected, attempting CSV query...")
                csv_results = self._query_csv_data(query, accessible_roles)
                if csv_results:
                    print(f"DEBUG RAG: CSV results found, using them")
                    all_results.append(csv_results)
                    combined_context.append(csv_results)
                    continue
                
                # If not a CSV query and no results, refuse cleanly
                print(f"DEBUG RAG: No CSV results found for query, refusing")
                response = (
                    f"I cannot answer '{query}' because it requires access to specific employee/operational data "
                    f"that is not available in the current document database. "
                    f"This type of structured data query requires a database system (e.g., HRMS, SQL database), "
                    f"not document-based retrieval."
                )
                state["ragAgent"] = {
                    "isCompleted": True,
                    "result": response,
                    "confidence": 0.0,
                    "forbiddenDepartments": forbidden_roles
                }
                return state
            
            # Regular vector store query
            dept_results = vector_store.query_multiple_departments(
                accessible_roles, 
                query, 
                top_k=5
            )
            
            # Combine results from all departments with clear attribution
            for dept, results in dept_results.items():
                if dept not in dept_sources:
                    dept_sources[dept] = []
                
                for result in results:
                    source_text = f"**SOURCE: {dept.upper()} Department**\n{result['text']}"
                    combined_context.append(source_text)
                    dept_sources[dept].append(result['text'][:100])  # Track first 100 chars
        
        if not combined_context:
            response = "No relevant information found in accessible departments."
            confidence = 0.0
        else:
            # Generate answer using LLM with clear source information
            context_str = "\n\n".join(combined_context)
            
            # Get conversation context from state
            conversation_context = state.get("conversationContext", "")
            
            prompt = self.rag_prompt.format_messages(
                conversation_context=conversation_context if conversation_context else "No previous context",
                context=context_str,
                query=" ".join(subqueries)
            )
            
            llm_response = self.llm.invoke(prompt)
            response = llm_response.content
            
            # Add source attribution summary
            if dept_sources:
                response += "\n\n" + "=" * 80 + "\n**SOURCES FROM INTERNAL DOCUMENTS:**\n"
                for dept, snippets in dept_sources.items():
                    response += f"- {dept.upper()}: {len(snippets)} matching document(s)\n"
            
            # Simple confidence based on results found
            confidence = min(0.9, 0.5 + (len(combined_context) * 0.1))
        
        # Add access denial note if there are forbidden departments
        if forbidden_roles:
            response += f"\n\n[Note: You don't have access to these departments: {', '.join(forbidden_roles)}. Some information may be incomplete.]"
        
        # Update state
        state["ragAgent"] = {
            "isCompleted": True,
            "result": response,
            "confidence": confidence,
            "forbiddenDepartments": forbidden_roles
        }
        
        return state
    
    def _query_csv_data(self, query: str, departments: List[str]) -> str:
        """
        Use vector similarity to find relevant CSVs, then answer from that data.
        
        Optimized approach:
        1. Search CSV summaries using vector similarity (replaces keyword matching + LLM relevance checks)
        2. Get top relevant CSVs
        3. Query only the relevant CSVs with a single LLM call
        
        Returns:
            Result string or empty string if no relevant CSV found
        """
        try:
            # STEP 1: Find relevant CSVs using vector similarity search (no LLM calls)
            print(f"DEBUG CSV: Searching for relevant CSVs using vector similarity...")
            
            relevant_csvs = vector_store.search_csv_summaries(
                query=query,
                departments=departments,
                top_k=3  # Get top 3 most relevant CSVs
            )
            
            if not relevant_csvs:
                print(f"DEBUG CSV: No relevant CSVs found via vector search")
                return ""
            
            print(f"DEBUG CSV: Found {len(relevant_csvs)} relevant CSV(s): {relevant_csvs}")
            
            # STEP 2: Query the relevant CSVs (single LLM call per CSV)
            for csv_file, dept in relevant_csvs:
                summary = vector_store.get_csv_summary(dept, csv_file)
                
                if not summary:
                    print(f"DEBUG CSV: No summary found for {csv_file}")
                    continue
                
                data_json = summary.get("data_json", "")
                csv_summary_text = summary.get("summary", "")
                
                if not data_json:
                    print(f"DEBUG CSV: No data_json found for {csv_file}")
                    continue
                
                try:
                    print(f"DEBUG CSV: Querying {csv_file} from {dept}...")
                    
                    # Single LLM call to query the CSV data
                    csv_query_prompt = self.csv_query_prompt.format_messages(
                        csv_summary=csv_summary_text,
                        csv_data=data_json[:10000],  # Use first 10KB of data
                        query=query
                    )
                    
                    csv_response = self.llm.invoke(csv_query_prompt)
                    result = f"[From {dept.upper()} - {csv_file}]\n{csv_response.content}"
                    
                    print(f"DEBUG CSV: Query succeeded for {csv_file}")
                    return result
                    
                except Exception as e:
                    print(f"DEBUG CSV: Error querying {csv_file}: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            print(f"DEBUG CSV: Could not query any of the relevant CSVs")
            return ""
            
        except Exception as e:
            print(f"DEBUG CSV: Error in _query_csv_data: {str(e)}")
            import traceback
            traceback.print_exc()
            return ""

# Global instance
rag_agent = RAGAgent()
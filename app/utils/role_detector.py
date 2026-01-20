# app/utils/role_detector.py
from typing import List, Dict
from langchain_core.prompts import ChatPromptTemplate
from app.config import settings
import json
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq


class RoleDetector:
    """LLM-based role detection - no simple keyword matching"""
    
    def __init__(self):
        self.llm = ChatGroq(
            model=settings.MODEL_NAME,
            temperature=0
        )
        
        self.role_detection_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a role detection assistant. Given a query and available roles/departments, 
determine which roles/departments are needed to answer the query.

Available roles/departments: {departments}

Analyze the query semantically and determine which departments would have relevant information.
Don't just do keyword matching - understand the intent and context.

Examples:
- "What's our hiring policy?" -> hr
- "Show me employee benefits" -> hr
- "What was last quarter's revenue?" -> financial
- "Upcoming marketing campaigns?" -> marketing
- "Latest research findings?" -> research
- "Manager approval process?" -> managers
- "Company policy on remote work?" -> administration, hr
- "Budget allocation for Q4?" -> financial, managers

Return ONLY a JSON array of department names, nothing else.
Example: ["hr", "financial"]"""),
            ("human", "Query: {query}\n\nWhich departments are needed?")
        ])
    
    def detect_required_roles(
        self, 
        query: str, 
        available_departments: List[str] = None
    ) -> List[str]:
        """
        Detect which roles/departments are required for a query
        
        Args:
            query: User's query
            available_departments: List of available departments
            
        Returns:
            List of required department names
        """
        if available_departments is None:
            available_departments = settings.DEPARTMENTS
        
        try:
            # Create prompt
            prompt = self.role_detection_prompt.format_messages(
                departments=", ".join(available_departments),
                query=query
            )
            
            # Get LLM response
            response = self.llm.invoke(prompt)
            content = response.content.strip()
            
            # Parse JSON response
            # Remove markdown code blocks if present
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            
            roles = json.loads(content)
            
            # Validate roles
            valid_roles = [r for r in roles if r in available_departments]
            
            return valid_roles if valid_roles else ["administration"]  # Fallback
            
        except Exception as e:
            print(f"Error in role detection: {str(e)}")
            # Fallback to simple keyword matching as last resort
            return self._fallback_detection(query, available_departments)
    
    def _fallback_detection(self, query: str, departments: List[str]) -> List[str]:
        """Fallback simple detection if LLM fails"""
        query_lower = query.lower()
        detected = []
        
        keywords = {
            "hr": ["employee", "hire", "hiring", "benefit", "leave", "vacation", "policy", "onboard"],
            "financial": ["revenue", "budget", "finance", "money", "cost", "expense", "profit", "sales"],
            "marketing": ["marketing", "campaign", "advertisement", "brand", "promotion"],
            "research": ["research", "study", "findings", "analysis", "data"],
            "managers": ["manager", "approval", "review", "oversight", "decision"],
            "administration": ["company", "organization", "policy", "admin", "general"]
        }
        
        for dept, words in keywords.items():
            if dept in departments and any(word in query_lower for word in words):
                detected.append(dept)
        
        return detected if detected else ["administration"]
    
    def check_user_access(
        self, 
        user_roles: List[str], 
        required_roles: List[str]
    ) -> Dict[str, bool]:
        """
        Check which required roles the user has access to
        
        Returns:
            {department: has_access}
        """
        access = {}
        for role in required_roles:
            access[role] = role in user_roles
        
        return access

    def get_accessible_roles(
        self, 
        user_roles: List[str], 
        required_roles: List[str]
    ) -> tuple[List[str], List[str]]:
        """
        Get accessible and forbidden roles
        
        Returns:
            (accessible_roles, forbidden_roles)
        """
        accessible = [r for r in required_roles if r in user_roles]
        forbidden = [r for r in required_roles if r not in user_roles]
        
        return accessible, forbidden

# Global instance
role_detector = RoleDetector()
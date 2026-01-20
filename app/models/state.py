from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

class SubQuery(BaseModel):
    query: str
    assignedAgent: str

class AgentState(BaseModel):
    isCompleted: bool = False
    result: Any = None
    confidence: float = 0.0

class RAGAgentState(AgentState):
    forbiddenDepartments: List[str] = Field(default_factory=list)

class ResearchAgentState(AgentState):
    missingInfo: str = ""
    isSecondCall: bool = False

class GlobalState(TypedDict):
    username: str
    roles: List[str]
    originalQuery: str
    subqueries: List[Dict[str, str]]  # [{query: str, assignedAgent: str}]
    agentsToUse: List[str]
    rolesRequired: List[str]
    conversationContext: str  # Conversation history as formatted string
    
    # Per-agent states
    ragAgent: Dict[str, Any]
    webSearchTool: Dict[str, Any]
    researchAgent: Dict[str, Any]
    repoAgent: Dict[str, Any]
    
    # Final results
    segregatedResults: str
    overallConfidence: float
    validationPassed: bool
    
    # Conversation memory
    conversationHistory: List[Dict[str, str]]  # [{role: str, content: str}]

def create_initial_state(username: str, roles: List[str], query: str) -> GlobalState:
    """Create initial global state for a request"""
    # Get conversation context from memory
    from app.models.memory import get_memory
    memory = get_memory(username)
    conversation_context = memory.get_context_string(last_n=5)
    
    return GlobalState(
        username=username,
        roles=roles,
        originalQuery=query,
        subqueries=[],
        agentsToUse=[],
        rolesRequired=[],
        conversationContext=conversation_context,
        
        ragAgent={
            "isCompleted": False,
            "result": None,
            "confidence": 0.0,
            "forbiddenDepartments": []
        },
        webSearchTool={
            "isCompleted": False,
            "result": None,
            "confidence": 0.0
        },
        researchAgent={
            "isCompleted": False,
            "result": None,
            "confidence": 0.0,
            "missingInfo": "",
            "isSecondCall": False
        },
        repoAgent={
            "isCompleted": False,
            "result": "Coming soon from RepoAgent",
            "confidence": 0.0
        },
        
        segregatedResults="",
        overallConfidence=0.0,
        validationPassed=False,
        conversationHistory=[]
    )
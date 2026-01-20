from typing import List, Dict
from datetime import datetime
from typing import Optional
from typing import Optional


class ConversationMemory:
    """Simple conversation memory - list of messages"""
    
    def __init__(self):
        self.messages: List[Dict[str, str]] = []
    
    def add_message(self, role: str, content: str):
        """Add a message to memory"""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat()
        })
    
    def get_messages(self, last_n: Optional[int] = None) -> List[Dict[str, str]]:
        """Get messages (optionally last N)"""
        if last_n:
            return self.messages[-last_n:]
        return self.messages
    
    def get_context_string(self, last_n: Optional[int] = None) -> str:
        """Get formatted context string for LLM"""
        messages = self.get_messages(last_n)
        context = []
        for msg in messages:
            context.append(f"{msg['role']}: {msg['content']}")
        return "\n".join(context)
    
    def clear(self):
        """Clear all messages"""
        self.messages = []

# Global memory store (in production, use Redis or similar)
memory_store: Dict[str, ConversationMemory] = {}

def get_memory(username: str) -> ConversationMemory:
    """Get or create memory for user"""
    if username not in memory_store:
        memory_store[username] = ConversationMemory()
    return memory_store[username]
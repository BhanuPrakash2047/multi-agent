# app/config.py
from pydantic_settings import BaseSettings
from typing import List

class Settings(BaseSettings):
    # App
    APP_NAME: str = "Multi-Agent Chatbot"
    DEBUG: bool = True
    
    # JWT
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # OpenAI
    # OPENAI_API_KEY: str
    MODEL_NAME: str = "llama-3.1-8b-instant"

    # EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # Departments
    DEPARTMENTS: List[str] = [
        "hr", "financial", "marketing", 
        "research", "managers", "administration"
    ]
    
    # Storage paths
    DOCUMENT_STORAGE_PATH: str = "storage/documents"
    EMBEDDING_STORAGE_PATH: str = "storage/embeddings"
    METADATA_STORAGE_PATH: str = "storage/metadata"
    
    # Agent settings
    MAX_REFLECTION_ITERATIONS: int = 2
    CONFIDENCE_THRESHOLD: float = 0.7
    
    # Chunking
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()


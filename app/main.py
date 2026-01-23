# app/main.py
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from datetime import timedelta
from typing import List, Optional, Union, Any
from pydantic import BaseModel

from app.config import settings
from app.auth.jwt_handler import (
    authenticate_user, create_access_token, 
    get_current_active_user
)
from app.auth.models import Token, LoginRequest, User
from app.agents.orchestrator import orchestrator
from app.rag.document_processor import DocumentProcessor
from app.rag.vector_store import vector_store
from app.models.memory import get_memory
from app.query.engine import QueryEngine

app = FastAPI(title=settings.APP_NAME)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    confidence: float
    validation_passed: bool
    agents_used: List[str]
    subqueries: List[dict]
    forbidden_departments: List[str]

class UploadResponse(BaseModel):
    message: str
    filename: str
    department: str
    chunks_created: int

# Initialize document processor
doc_processor = DocumentProcessor()

# Initialize query engine
query_engine = QueryEngine()

# ========== Authentication Endpoints ==========

@app.post("/auth/login", response_model=Token)
async def login(login_request: LoginRequest):
    """Login endpoint - returns JWT token"""
    user = authenticate_user(login_request.username, login_request.password)
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/auth/me", response_model=User)
async def get_current_user_info(current_user: User = Depends(get_current_active_user)):

    """Get current user information"""
    print("Current user:", current_user.username)
    return current_user

# ========== Chat Endpoints ==========

@app.post("/chat/query", response_model=QueryResponse)
async def process_query(
    request: QueryRequest,
    current_user: User = Depends(get_current_active_user)
):
    """
    Process a user query through the multi-agent system
    """
    try:
        result = await orchestrator.process_query(
            username=current_user.username,
            user_roles=current_user.roles,
            query=request.query
        )
        
        return QueryResponse(**result)
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )

@app.get("/chat/history")
async def get_chat_history(
    current_user: User = Depends(get_current_active_user)
):
    """Get conversation history for current user"""
    memory = get_memory(current_user.username)
    return {
        "username": current_user.username,
        "messages": memory.get_messages()
    }

@app.delete("/chat/history")
async def clear_chat_history(
    current_user: User = Depends(get_current_active_user)
):
    """Clear conversation history for current user"""
    memory = get_memory(current_user.username)
    memory.clear()
    return {"message": "Chat history cleared"}

# ========== Query Engine Endpoint ==========

class QueryEngineResponse(BaseModel):
    answer: str
    confidence: Optional[float] = None
    query_type: Optional[str] = None
    sources: Optional[List[Any]] = None
    metadata: Optional[dict] = None

@app.post("/query/repo", response_model=QueryEngineResponse)
async def query_repo(
    request: QueryRequest,
    current_user: User = Depends(get_current_active_user)
):
    """
    Direct query endpoint - just pass the query, LLM determines everything
    
    The LLM automatically:
    - Classifies query type (structural, dependency, semantic, etc.)
    - Selects optimal retrieval strategies
    - Processes and synthesizes answer
    
    No need to specify anything - just ask your question!
    """
    try:
        result = query_engine.query(request.query)
        
        return QueryEngineResponse(
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.0),
            query_type=result.get("query_type", "unknown"),
            sources=result.get("sources", []),
            metadata={
                "query": request.query,
                "user": current_user.username,
                "user_roles": current_user.roles
            }
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )

# ========== Document Management Endpoints ==========

@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    department: str = Form(...),
    current_user: User = Depends(get_current_active_user)
):
    """
    Upload a document to a specific department
    User must have access to that department
    """
    # Check if user has access to this department
    if department not in current_user.roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You don't have access to {department} department"
        )
    
    try:
        # Read file content
        file_content = await file.read()
        
        # Save file
        file_path = doc_processor.save_document(
            file_content=file_content,
            filename=file.filename,
            department=department,
            user_roles=current_user.roles
        )
        
        # Process document and create embeddings
        chunks = doc_processor.process_document(
            file_path=file_path,
            department=department,
            metadata={
                "uploaded_by": current_user.username,
                "department": department
            }
        )
        
        # Validate chunks were created and are in correct format
        if not chunks:
            raise ValueError(f"No chunks returned from document processing: {file.filename}. File may be empty or unsupported format.")
        
        if not isinstance(chunks, list):
            raise ValueError(f"Invalid chunks format: expected list, got {type(chunks).__name__}")
        
        if len(chunks) == 0:
            raise ValueError(f"Chunks list is empty for document: {file.filename}")
        
        # Validate each chunk has text
        valid_chunk_count = sum(1 for c in chunks if isinstance(c, dict) and c.get("text") and str(c.get("text")).strip())
        if valid_chunk_count == 0:
            raise ValueError(f"No chunks with non-empty text in document: {file.filename}")
        
        # If CSV, save summary and embed it BEFORE adding to vector store
        if file.filename.endswith(('.csv', '.xlsx', '.xls')):
            for chunk in chunks:
                if chunk["metadata"].get("type") == "csv_summary":
                    # Extract data_json from chunk level (not from metadata)
                    data_json = chunk.get("_data_json", "")
                    summary_data = {
                        "summary": chunk["text"],
                        "data_json": data_json,
                        "columns": chunk["metadata"].get("columns", []),
                        "row_count": chunk["metadata"].get("row_count", 0)
                    }
                    
                    # Save summary metadata
                    vector_store.save_csv_summary(
                        department, 
                        file.filename,
                        summary_data
                    )
                    
                    # Embed the summary text for vector-based search
                    print(f"Adding CSV summary embedding for {file.filename}...")
                    vector_store.add_csv_summary_embedding(
                        department=department,
                        filename=file.filename,
                        summary_text=chunk["text"]
                    )
        
        # Add to vector store (now without large data_json in metadata)
        try:
            vector_store.add_documents(department, chunks)
        except ValueError as chunk_error:
            raise ValueError(f"Failed to add document to vector store: {str(chunk_error)}")
        
        return UploadResponse(
            message="Document uploaded and processed successfully",
            filename=file.filename,
            department=department,
            chunks_created=len(chunks)
        )
    
    except PermissionError as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(e)
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        error_msg = str(e)
        # Check for PDF OCR errors
        if "scanned PDF" in error_msg.lower() or "ocr" in error_msg.lower():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=error_msg
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error uploading document: {error_msg}"
        )

@app.get("/documents/list/{department}")
async def list_documents(
    department: str,
    current_user: User = Depends(get_current_active_user)
):
    """List all documents in a department"""
    if department not in current_user.roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You don't have access to {department} department"
        )
    
    documents = doc_processor.list_documents(department)
    
    return {
        "department": department,
        "documents": documents,
        "count": len(documents)
    }

@app.get("/departments")
async def get_departments(
    current_user: User = Depends(get_current_active_user)
):
    """Get all departments and user's access"""
    return {
        "all_departments": settings.DEPARTMENTS,
        "user_departments": current_user.roles
    }

# ========== Health Check ==========

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Multi-Agent Role-Based Chatbot API",
        "version": "1.0.0",
        "status": "active"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    import os
    uvicorn.run(app, host="0.0.0.0", port=8000)
# app/rag/document_processor.py
import os
from typing import List, Dict, Optional
from pathlib import Path
import pypdf
import docx
import pandas as pd
import markdown
from app.config import settings
from app.rag.chunking_strategies import get_chunking_strategy

class DocumentProcessor:
    """Processes different document types for RAG"""
    
    @staticmethod
    def extract_text_from_pdf(file_path: str) -> str:
        """Extract text from PDF"""
        text_parts = []
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                
                # Try to extract text from all pages
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text and text.strip():
                            text_parts.append(text)
                    except Exception as page_error:
                        # Log page extraction error but continue with other pages
                        continue
            
            extracted_text = "\n\n".join(text_parts).strip()
            
            if not extracted_text:
                # If no text extracted, provide informative error
                raise Exception(
                    "No text could be extracted from the PDF. "
                    "This may be a scanned PDF (image-based) which requires OCR processing, "
                    "or the PDF may be corrupted. "
                    "Please use a text-based PDF or an OCR tool to convert it first."
                )
            
            return extracted_text
            
        except Exception as e:
            # Re-raise with context
            if "No text could be extracted" in str(e):
                raise
            raise Exception(f"Error reading PDF: {str(e)}")
    
    @staticmethod
    def extract_text_from_docx(file_path: str) -> str:
        """Extract text from Word document"""
        try:
            doc = docx.Document(file_path)
            text_parts = []
            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text)
            return "\n\n".join(text_parts)
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")
    
    @staticmethod
    def extract_text_from_txt(file_path: str) -> str:
        """Extract text from plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            raise Exception(f"Error reading TXT: {str(e)}")
    
    @staticmethod
    def extract_text_from_md(file_path: str) -> str:
        """Extract text from Markdown file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            raise Exception(f"Error reading MD: {str(e)}")
    
    @staticmethod
    def extract_text_from_csv(file_path: str) -> str:
        """Extract text representation from CSV"""
        try:
            df = pd.read_csv(file_path)
            # Return CSV as string for chunking strategy to handle
            return df.to_csv(index=False)
        except Exception as e:
            raise Exception(f"Error reading CSV: {str(e)}")
    
    @staticmethod
    def extract_text_from_excel(file_path: str) -> str:
        """Extract text from Excel file"""
        try:
            df = pd.read_excel(file_path)
            return df.to_csv(index=False)
        except Exception as e:
            raise Exception(f"Error reading Excel: {str(e)}")
    
    def process_document(
        self, 
        file_path: str, 
        department: str,
        metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Process a document and return chunks with metadata
        
        Returns:
            List of chunks: [{text: str, metadata: dict}]
        """
        file_extension = Path(file_path).suffix.lower()
        
        # Extract text based on file type
        extractors = {
            '.pdf': self.extract_text_from_pdf,
            '.docx': self.extract_text_from_docx,
            '.doc': self.extract_text_from_docx,
            '.txt': self.extract_text_from_txt,
            '.md': self.extract_text_from_md,
            '.csv': self.extract_text_from_csv,
            '.xlsx': self.extract_text_from_excel,
            '.xls': self.extract_text_from_excel,
        }
        
        extractor = extractors.get(file_extension)
        if not extractor:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        content = extractor(file_path)
        
        # Get appropriate chunking strategy
        chunking_strategy = get_chunking_strategy(file_extension)
        
        # Prepare metadata
        if metadata is None:
            metadata = {}
        
        metadata.update({
            "department": department,
            "file_path": file_path,
            "file_name": Path(file_path).name,
            "file_type": file_extension
        })
        
        # Chunk the content
        chunks = chunking_strategy.chunk(content, metadata)
        
        return chunks
    
    def save_document(
        self, 
        file_content: bytes, 
        filename: str, 
        department: str,
        user_roles: List[str]
    ) -> str:
        """
        Save uploaded document to appropriate department folder
        
        Args:
            file_content: File bytes
            filename: Original filename
            department: Department name
            user_roles: User's roles for access validation
            
        Returns:
            Path where file was saved
        """
        # Check if user has access to this department
        if department not in user_roles:
            raise PermissionError(
                f"User does not have access to {department} department"
            )
        
        # Create department directory if it doesn't exist
        dept_path = Path(settings.DOCUMENT_STORAGE_PATH) / department
        dept_path.mkdir(parents=True, exist_ok=True)
        
        # Save file
        file_path = dept_path / filename
        with open(file_path, 'wb') as f:
            f.write(file_content)
        
        return str(file_path)
    
    def list_documents(self, department: str) -> List[str]:
        """List all documents in a department"""
        dept_path = Path(settings.DOCUMENT_STORAGE_PATH) / department
        if not dept_path.exists():
            return []
        
        return [str(f) for f in dept_path.iterdir() if f.is_file()]
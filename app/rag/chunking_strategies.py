# app/rag/chunking_strategies.py
import re
from typing import List, Dict
import pandas as pd
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownTextSplitter
)
from app.config import settings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

class ChunkingStrategy:
    """Base class for chunking strategies"""
    
    def chunk(self, content: str, metadata: Dict = None) -> List[Dict]:
        """
        Returns list of chunks with metadata
        [{text: str, metadata: dict}]
        """
        raise NotImplementedError

class TextChunkingStrategy(ChunkingStrategy):
    """Chunking for plain text - uses paragraphs and headings"""

    def chunk(self, content: str, metadata: Dict = None) -> List[Dict]:
        if metadata is None:
            metadata = {}

        chunks = []

        MAX_CHUNK_SIZE = settings.CHUNK_SIZE
        OVERLAP_SIZE = int(MAX_CHUNK_SIZE * 0.15)

        content = content.replace("\r\n", "\n").replace("\r", "\n")
        paragraphs = re.split(r'\n\s*\n', content)

        current_heading = ""
        current_chunk = ""

        def is_heading(text: str) -> bool:
            if len(text) > 120:
                return False
            return (
                bool(re.match(r'^#+\s+', text)) or
                bool(re.match(r'^\d+(\.\d+)*\s+', text)) or
                text.isupper() or
                text.istitle()
            )

        def flush_chunk():
            nonlocal current_chunk
            if current_chunk.strip():
                chunks.append({
                    "text": current_chunk.strip(),
                    "metadata": {**metadata, "heading": current_heading}
                })
                current_chunk = current_chunk[-OVERLAP_SIZE:]

        def split_large_text(text: str) -> List[str]:
            """Split very large paragraphs safely with overlap"""
            parts = []
            start = 0
            length = len(text)

            while start < length:
                end = start + MAX_CHUNK_SIZE
                part = text[start:end]
                parts.append(part)
                start = end - OVERLAP_SIZE  # overlap

            return parts

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Heading detection
            if is_heading(para):
                flush_chunk()
                current_heading = para
                continue

            # Handle extremely large paragraph
            if len(para) > MAX_CHUNK_SIZE:
                flush_chunk()
                large_parts = split_large_text(para)
                for part in large_parts:
                    chunks.append({
                        "text": part.strip(),
                        "metadata": {**metadata, "heading": current_heading}
                    })
                current_chunk = ""
                continue

            # Normal paragraph handling
            if current_chunk:
                current_chunk += "\n\n" + para
            else:
                current_chunk = para

            if len(current_chunk) >= MAX_CHUNK_SIZE:
                flush_chunk()

        if current_chunk.strip():
            chunks.append({
                "text": current_chunk.strip(),
                "metadata": {**metadata, "heading": current_heading}
            })

        return chunks

class MarkdownChunkingStrategy(ChunkingStrategy):
    """Chunking for Markdown - respects structure"""
    
    def chunk(self, content: str, metadata: Dict = None) -> List[Dict]:
        if metadata is None:
            metadata = {}
        
        splitter = MarkdownTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )
        
        chunks_text = splitter.split_text(content)
        
        chunks = []
        for i, chunk_text in enumerate(chunks_text):
            # Extract heading from chunk
            heading_match = re.search(r'^#+\s+(.+)$', chunk_text, re.MULTILINE)
            heading = heading_match.group(1) if heading_match else ""
            
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    **metadata, 
                    "heading": heading,
                    "chunk_index": i
                }
            })
        
        return chunks

class PDFChunkingStrategy(ChunkingStrategy):
    """Chunking for PDFs - uses headings and structure"""

    def chunk(self, content: str, metadata: Dict = None) -> List[Dict]:
        if metadata is None:
            metadata = {}

        chunks = []

        MAX_CHUNK_SIZE = settings.CHUNK_SIZE
        OVERLAP_SIZE = int(MAX_CHUNK_SIZE * 0.15)
        MIN_CHUNK_SIZE = 30  # Reduced from 50 to be more lenient with PDFs

        lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")

        current_heading = ""
        current_chunk = ""

        def is_heading(line: str) -> bool:
            if not line or len(line) > 120:
                return False

            return (
                line.isupper() or
                bool(re.match(r'^\d+(\.\d+)*\.?\s+[A-Z]', line)) or
                bool(re.match(r'^[A-Z][a-z]+(\s+[A-Z][a-z]+)*$', line))
            )

        def flush_chunk():
            nonlocal current_chunk
            if len(current_chunk.strip()) >= MIN_CHUNK_SIZE:
                chunks.append({
                    "text": current_chunk.strip(),
                    "metadata": {**metadata, "heading": current_heading}
                })
                current_chunk = current_chunk[-OVERLAP_SIZE:]

        def split_large_text(text: str) -> List[str]:
            parts = []
            start = 0
            length = len(text)

            while start < length:
                end = start + MAX_CHUNK_SIZE
                parts.append(text[start:end])
                start = end - OVERLAP_SIZE

            return parts

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Heading detected
            if is_heading(line):
                flush_chunk()
                current_heading = line
                continue

            # Append line
            if current_chunk:
                current_chunk += "\n" + line
            else:
                current_chunk = line

            # Handle oversized chunk
            if len(current_chunk) >= MAX_CHUNK_SIZE:
                large_parts = split_large_text(current_chunk)
                for part in large_parts[:-1]:
                    if len(part.strip()) >= MIN_CHUNK_SIZE:
                        chunks.append({
                            "text": part.strip(),
                            "metadata": {**metadata, "heading": current_heading}
                        })
                current_chunk = large_parts[-1]

        # Final flush
        if len(current_chunk.strip()) >= MIN_CHUNK_SIZE:
            chunks.append({
                "text": current_chunk.strip(),
                "metadata": {**metadata, "heading": current_heading}
            })
        
        # If no chunks created, fall back to RecursiveCharacterTextSplitter
        if not chunks and content.strip():
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=MAX_CHUNK_SIZE,
                chunk_overlap=OVERLAP_SIZE,
                separators=["\n\n", "\n", " ", ""]
            )
            chunks_text = splitter.split_text(content)
            for i, chunk_text in enumerate(chunks_text):
                chunks.append({
                    "text": chunk_text,
                    "metadata": {**metadata, "chunk_index": i}
                })
        
        return chunks
class WordChunkingStrategy(ChunkingStrategy):
    """Chunking for Word documents"""
    
    def chunk(self, content: str, metadata: Dict = None) -> List[Dict]:
        # Use similar strategy as PDF
        strategy = PDFChunkingStrategy()
        return strategy.chunk(content, metadata)

class CSVChunkingStrategy(ChunkingStrategy):
    """Special handling for CSV/structured data - uses LLM to generate intelligent summaries"""
    
    def __init__(self):
        """Initialize with LLM for summary generation"""
        self.llm = ChatGroq(
            model=settings.MODEL_NAME,
            temperature=0
        )
        
        self.summary_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a data analyst. Analyze the provided CSV data structure and generate a comprehensive, semantically rich summary.

The summary should be useful for determining if queries are relevant to this data. Include:

1. Overall Purpose: What does this data represent?
2. Key Entities: What main entities/objects are in this data?
3. Data Fields: List all columns with their purposes
4. Data Types: Include what types of data each column contains
5. Sample Values: Show concrete examples from the data
6. Numeric Ranges: For numeric fields, show min/max/average
7. Categories: For categorical fields, show unique values
8. Relationships: How do entities relate (e.g., manager-employee)
9. Use Cases: What questions can be answered with this data?

Make the summary detailed and searchable so queries about salary, employees, departments, etc. can be matched accurately."""),
            ("human", "{data_structure}")
        ])
    
    def chunk(self, content: str, metadata: Dict = None) -> List[Dict]:
        if metadata is None:
            metadata = {}
        
        try:
            # Parse CSV
            from io import StringIO
            df = pd.read_csv(StringIO(content))
            
            # Generate data structure description for LLM
            structure_parts = []
            structure_parts.append(f"Dataset: {len(df)} rows × {len(df.columns)} columns\n")
            structure_parts.append("Columns:\n")
            
            for col in df.columns:
                dtype = df[col].dtype
                non_null = df[col].count()
                structure_parts.append(f"\n{col} ({dtype}):")
                
                # Sample values
                samples = df[col].dropna().head(5).unique().tolist()
                structure_parts.append(f"  Samples: {samples}")
                
                # Statistics
                if pd.api.types.is_numeric_dtype(df[col]):
                    structure_parts.append(
                        f"  Range: {df[col].min()} to {df[col].max()}, "
                        f"Average: {df[col].mean():.2f}"
                    )
                
                if pd.api.types.is_object_dtype(df[col]):
                    unique_count = df[col].nunique()
                    structure_parts.append(f"  Unique values: {unique_count}")
                    if unique_count <= 15:
                        unique_vals = sorted(df[col].dropna().unique().tolist())
                        structure_parts.append(f"  Values: {unique_vals}")
            
            data_structure = "\n".join(structure_parts)
            
            # Use LLM to generate intelligent summary
            print(f"DEBUG: Generating LLM summary for structured data...")
            try:
                summary_messages = self.summary_prompt.format_messages(
                    data_structure=data_structure
                )
                summary_response = self.llm.invoke(summary_messages)
                llm_summary = summary_response.content
                print(f"DEBUG: LLM summary generated successfully")
            except Exception as e:
                print(f"DEBUG: LLM summary generation failed: {e}, using programmatic summary")
                # Fallback to programmatic summary
                llm_summary = data_structure
            
            # Store the actual data as JSON for querying
            data_json = df.to_json(orient='records')
            
            chunks = [{
                "text": llm_summary,
                "metadata": {
                    **metadata,
                    "type": "csv_summary",
                    "row_count": len(df),
                    "columns": ",".join(df.columns.tolist()),
                },
                # Store data_json at chunk level (not metadata) for later extraction
                "_data_json": data_json
            }]
            
            return chunks
            
        except Exception as e:
            print(f"DEBUG: Error in CSVChunkingStrategy: {e}")
            # Fallback to text chunking
            return TextChunkingStrategy().chunk(content, metadata)

def get_chunking_strategy(file_extension: str) -> ChunkingStrategy:
    """Get appropriate chunking strategy based on file type"""
    strategies = {
        '.txt': TextChunkingStrategy(),
        '.md': MarkdownChunkingStrategy(),
        '.pdf': PDFChunkingStrategy(),
        '.docx': WordChunkingStrategy(),
        '.doc': WordChunkingStrategy(),
        '.csv': CSVChunkingStrategy(),
        '.xlsx': CSVChunkingStrategy(),
        '.xls': CSVChunkingStrategy(),
    }
    
    return strategies.get(file_extension.lower(), TextChunkingStrategy())
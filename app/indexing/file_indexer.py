"""
PHASE 2: FILE-LEVEL LLM INDEXING
This module reads every file and extracts semantic information using Groq LLM.
Produces JSON summaries for each file with responsibility, dependencies, and concerns.

Author: AI System
Version: 1.0.0
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import hashlib
import sys

from groq import Groq

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FileIndexer:
    """
    Indexes source files using Groq LLM to extract semantic information.
    
    Responsibilities:
    - Read file content from disk
    - Call Groq API with structured prompt
    - Parse and validate LLM response
    - Store JSON summaries with caching
    - Track indexing progress and errors
    """
    
    def __init__(
        self,
        scan_results_path: str,
        output_dir: str,
        groq_api_key: Optional[str] = None,
        batch_size: int = 1
    ):
        """
        Initialize FileIndexer.
        
        Args:
            scan_results_path: Path to Phase 0 scan_results.json
            output_dir: Directory to store metadata JSON files
            groq_api_key: Groq API key (defaults to GROQ_API_KEY env var)
            batch_size: Number of concurrent files (1 for sequential)
        """
        self.scan_results_path = Path(scan_results_path)
        self.output_dir = Path(output_dir) / "files"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize Groq client
        self.groq_api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not found in environment or arguments")
        
        self.client = Groq(api_key=self.groq_api_key)
        self.batch_size = batch_size
        
        # Load scan results
        with open(self.scan_results_path, "r") as f:
            self.scan_results = json.load(f)
        
        self.files = self.scan_results["files"]
        self.repo_root = self.scan_results["metadata"]["root_path"]
        
        # Statistics
        self.indexed_count = 0
        self.cached_count = 0
        self.failed_count = 0
        self.errors = []
        
        logger.info(f"FileIndexer initialized")
        logger.info(f"  Files to index: {len(self.files)}")
        logger.info(f"  Output directory: {self.output_dir}")
    
    @staticmethod
    def get_system_prompt() -> str:
        """Get the system prompt for LLM."""
        return """You are an expert code analyzer. Analyze source code files and extract COMPREHENSIVE semantic information.
Return ONLY valid JSON. No markdown, no explanations, no preamble."""
    
    @staticmethod
    def get_user_prompt(file_path: str, file_content: str) -> str:
        """
        Get the user prompt for analyzing a specific file.
        
        Args:
            file_path: Relative path to the file
            file_content: Full file content
            
        Returns:
            Formatted user prompt
        """
        return f"""Analyze this source code file and extract comprehensive semantic information.

File: {file_path}

---FILE START---
{file_content}
---FILE END---

Extract and return ONLY valid JSON with these 14 sections:

1. identity: path, filename, language, file_type, importance_score
2. semantic_contract: primary_responsibility, design_intent, design_pattern, module_level_goal
3. api_contracts: public_functions, exposed_endpoints, data_types
4. configuration: uses_config_from, config_keys
5. data_flow: reads_from, writes_to, entities_involved, database_operations
6. execution_flow: entry_points, call_sequences with name, steps, is_async, typical_latency_ms
7. dependencies: internal and external dependencies with module, reason, dependency_type, criticality
8. error_handling: exceptions_raised, validation_points, security_checks
9. code_metrics: lines_of_code, functions_count, classes_count, cyclomatic_complexity, test_coverage
10. performance: bottlenecks, scalability, concurrency_safe, memory_profile
11. concerns: security, performance, error_handling, logging, maintainability (each with coverage, aspects, risks)
12. semantic_understanding: why_this_file_exists, problem_it_solves, design_decisions, implicit_contracts
13. keywords: array of 20-30 relevant keywords
14. summary: one paragraph describing file purpose and key features

Return ONLY valid JSON with all 14 sections. Be specific and accurate."""
    
    def _compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA-256 hash of file."""
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.warning(f"Could not hash {file_path}: {e}")
            return ""
    
    def _get_cache_path(self, file_record: Dict) -> Path:
        """Get the output path for a file's metadata."""
        # Create clean filename from path
        file_path = file_record["path"]
        clean_name = file_path.replace("/", "_").replace("\\", "_")
        return self.output_dir / f"{clean_name}.json"
    
    def _should_reindex(self, file_record: Dict) -> bool:
        """
        Check if file needs re-indexing.
        
        Returns True if:
        - Cache file doesn't exist, OR
        - File hash has changed
        """
        cache_path = self._get_cache_path(file_record)
        
        if not cache_path.exists():
            return True
        
        # Check if hash matches
        try:
            with open(cache_path, "r") as f:
                cached = json.load(f)
                cached_hash = cached.get("_metadata", {}).get("file_hash")
                current_hash = file_record.get("hash")
                
                if cached_hash and current_hash and cached_hash == current_hash:
                    return False
        except Exception as e:
            logger.warning(f"Could not read cache for {file_record['path']}: {e}")
        
        return True
    
    def _call_groq_api(self, file_content: str, file_path: str, retries: int = 3) -> Optional[str]:
        """
        Call Groq API to analyze file.
        
        Args:
            file_content: File content to analyze
            file_path: Path to file (for context)
            retries: Number of retries on failure
            
        Returns:
            LLM response or None if failed
        """
        for attempt in range(retries):
            try:
                message = self.client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {
                            "role": "system",
                            "content": self.get_system_prompt()
                        },
                        {
                            "role": "user",
                            "content": self.get_user_prompt(file_path, file_content)
                        }
                    ],
                    temperature=0,  # Deterministic
                    max_tokens=2000,
                    top_p=0.95
                )
                
                return message.choices[0].message.content
            
            except Exception as e:
                logger.warning(f"API call attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    import time
                    wait_time = 2 ** attempt  # Exponential backoff
                    logger.info(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    return None
    
    def _parse_json_response(self, response: str) -> Optional[Dict]:
        """
        Parse JSON response from LLM.
        
        Args:
            response: Raw response from LLM
            
        Returns:
            Parsed JSON dict or None if parsing failed
        """
        try:
            # Try direct parse
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code blocks
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                if end > start:
                    try:
                        return json.loads(response[start:end].strip())
                    except json.JSONDecodeError:
                        pass
            
            if "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                if end > start:
                    try:
                        return json.loads(response[start:end].strip())
                    except json.JSONDecodeError:
                        pass
            
            logger.warning("Could not parse JSON response")
            return None
    
    def _validate_schema(self, data: Dict) -> Tuple[bool, List[str]]:
        """
        Validate JSON against expected schema.
        
        Args:
            data: Parsed JSON to validate
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        # Required top-level keys for new 14-section schema
        required = ["identity", "semantic_contract", "api_contracts", "dependencies", "keywords", "summary"]
        for key in required:
            if key not in data:
                errors.append(f"Missing required key: {key}")
        
        # Validate identity
        if "identity" in data:
            identity = data["identity"]
            if not isinstance(identity, dict):
                errors.append("identity must be an object")
            elif "path" not in identity:
                errors.append("identity missing 'path'")
        
        # Validate semantic_contract (no specific sub-field requirements now)
        if "semantic_contract" in data:
            if not isinstance(data["semantic_contract"], dict):
                errors.append("semantic_contract must be an object")
        
        # Validate dependencies (flexible - can be dict or list)
        if "dependencies" in data:
            deps = data["dependencies"]
            if not isinstance(deps, (dict, list)):
                errors.append("dependencies must be an object or array")
        
        # Validate keywords
        if "keywords" in data:
            if not isinstance(data["keywords"], list) or len(data["keywords"]) == 0:
                errors.append("keywords must be non-empty array")
        
        # Validate summary
        if "summary" in data:
            if not isinstance(data["summary"], str) or len(data["summary"]) < 10:
                errors.append("summary must be non-empty string")
        
        return len(errors) == 0, errors
    
    def _create_fallback_summary(self, file_record: Dict, content: str) -> Dict:
        """
        Create a fallback summary if LLM fails.
        
        Args:
            file_record: From scan_results.json
            content: File content
            
        Returns:
            Minimal but valid summary dict matching 14-section schema
        """
        logger.warning(f"Creating fallback summary for {file_record['path']}")
        
        return {
            "identity": {
                "path": file_record["path"],
                "filename": Path(file_record["path"]).name,
                "language": file_record["language"],
                "file_type": file_record["file_type"],
                "importance_score": 0.3
            },
            "semantic_contract": {
                "primary_responsibility": f"[Fallback] {file_record['file_type']} file",
                "design_intent": "Analysis failed",
                "design_pattern": [],
                "module_level_goal": "Unknown"
            },
            "api_contracts": {
                "public_functions": [],
                "exposed_endpoints": [],
                "data_types": []
            },
            "configuration": {
                "uses_config_from": [],
                "config_keys": []
            },
            "data_flow": {
                "reads_from": [],
                "writes_to": [],
                "entities_involved": [],
                "database_operations": []
            },
            "execution_flow": {
                "entry_points": [],
                "call_sequences": []
            },
            "dependencies": {
                "internal": [],
                "external": []
            },
            "error_handling": {
                "exceptions_raised": [],
                "validation_points": [],
                "security_checks": []
            },
            "code_metrics": {
                "lines_of_code": 0,
                "functions_count": 0,
                "classes_count": 0,
                "cyclomatic_complexity": 0,
                "test_coverage": 0,
                "code_quality_issues": []
            },
            "performance": {
                "bottlenecks": [],
                "scalability": "Unknown",
                "concurrency_safe": False,
                "memory_profile": "Unknown"
            },
            "concerns": {
                "security": {"coverage": 0.0, "aspects": [], "confidence": 0.0, "known_risks": [], "recommendations": []},
                "performance": {"coverage": 0.0, "aspects": [], "confidence": 0.0, "known_risks": [], "recommendations": []},
                "error_handling": {"coverage": 0.0, "aspects": [], "confidence": 0.0, "known_risks": [], "recommendations": []},
                "logging": {"coverage": 0.0, "aspects": [], "confidence": 0.0, "known_risks": [], "recommendations": []},
                "maintainability": {"coverage": 0.0, "aspects": [], "confidence": 0.0, "known_risks": [], "recommendations": []}
            },
            "semantic_understanding": {
                "why_this_file_exists": "Unknown - analysis failed",
                "problem_it_solves": "Unknown",
                "design_decisions": {},
                "implicit_contracts": []
            },
            "keywords": [file_record["language"], file_record["file_type"]],
            "summary": f"Fallback summary - LLM analysis failed for {file_record['file_type']} file at {file_record['path']}"
        }
    
    def index_file(self, file_record: Dict) -> bool:
        """
        Index a single file using LLM.
        
        Args:
            file_record: File entry from scan_results.json
            
        Returns:
            True if successful, False if failed
        """
        file_path = Path(self.repo_root) / file_record["path"]
        
        # Check cache
        if not self._should_reindex(file_record):
            logger.info(f"⏭️  CACHED: {file_record['path']}")
            self.cached_count += 1
            return True
        
        try:
            # Read file content
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Call LLM
            logger.info(f"📝 INDEXING: {file_record['path']} ({len(content)} bytes)")
            response = self._call_groq_api(content, file_record["path"])
            
            if not response:
                logger.error(f"❌ API FAILED: {file_record['path']}")
                self.failed_count += 1
                self.errors.append((file_record['path'], "API call failed"))
                return False
            
            # Parse JSON
            data = self._parse_json_response(response)
            if not data:
                logger.error(f"❌ JSON PARSE FAILED: {file_record['path']}")
                self.failed_count += 1
                self.errors.append((file_record['path'], "JSON parsing failed"))
                return False
            
            # Validate schema
            is_valid, validation_errors = self._validate_schema(data)
            if not is_valid:
                logger.warning(f"⚠️  SCHEMA ISSUES: {file_record['path']}")
                for err in validation_errors:
                    logger.warning(f"   - {err}")
                # Continue anyway - use fallback
                data = self._create_fallback_summary(file_record, content)
            
            # Add metadata
            data["_metadata"] = {
                "file_hash": file_record["hash"],
                "indexed_at": datetime.utcnow().isoformat() + "Z",
                "file_size": len(content),
                "language": file_record["language"]
            }
            
            # Save to disk
            output_path = self._get_cache_path(file_record)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✅ INDEXED: {file_record['path']} → {output_path.name}")
            self.indexed_count += 1
            return True
        
        except UnicodeDecodeError as e:
            logger.error(f"❌ ENCODING ERROR: {file_record['path']}: {e}")
            self.failed_count += 1
            self.errors.append((file_record['path'], f"Encoding error: {e}"))
            return False
        
        except FileNotFoundError as e:
            logger.error(f"❌ FILE NOT FOUND: {file_path}")
            self.failed_count += 1
            self.errors.append((file_record['path'], "File not found"))
            return False
        
        except Exception as e:
            logger.error(f"❌ UNEXPECTED ERROR: {file_record['path']}: {e}")
            self.failed_count += 1
            self.errors.append((file_record['path'], f"Unexpected error: {e}"))
            return False
    
    def run_batch(self, limit: Optional[int] = None) -> Dict[str, Any]:
        """
        Index all files in batch.
        
        Args:
            limit: Max files to index (for testing)
            
        Returns:
            Summary report
        """
        logger.info("\n" + "="*70)
        logger.info("PHASE 2: FILE-LEVEL LLM INDEXING - STARTING")
        logger.info("="*70)
        
        files_to_process = self.files[:limit] if limit else self.files
        
        for idx, file_record in enumerate(files_to_process, 1):
            logger.info(f"\n[{idx}/{len(files_to_process)}] Processing {file_record['path']}")
            self.index_file(file_record)
        
        # Generate report
        report = {
            "status": "success" if self.failed_count == 0 else "partial",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "statistics": {
                "total_files": len(files_to_process),
                "indexed": self.indexed_count,
                "cached": self.cached_count,
                "failed": self.failed_count
            },
            "errors": self.errors
        }
        
        logger.info("\n" + "="*70)
        logger.info("PHASE 2: COMPLETE")
        logger.info("="*70)
        logger.info(f"\n📊 SUMMARY:")
        logger.info(f"   Total: {len(files_to_process)}")
        logger.info(f"   Indexed: {self.indexed_count}")
        logger.info(f"   Cached: {self.cached_count}")
        logger.info(f"   Failed: {self.failed_count}")
        
        if self.errors:
            logger.info(f"\n❌ ERRORS ({len(self.errors)}):")
            for file_path, error in self.errors:
                logger.info(f"   - {file_path}: {error}")
        
        return report


def main():
    """Main entry point for Phase 2."""
    from app.config import settings
    
    logger.info("Phase 2: File-level LLM Indexing")
    
    scan_results_path = Path(settings.METADATA_STORAGE_PATH) / "scan_results.json"
    
    if not scan_results_path.exists():
        logger.error(f"Scan results not found: {scan_results_path}")
        logger.info("Run Phase 0 first: python -m app.indexing.repo_scanner")
        return
    
    try:
        indexer = FileIndexer(
            scan_results_path=str(scan_results_path),
            output_dir=settings.METADATA_STORAGE_PATH
        )
        
        # For testing, limit to 3 files first
        report = indexer.run_batch(limit=3)
        logger.info(f"\nReport: {json.dumps(report, indent=2)}")
        
    except Exception as e:
        logger.error(f"Phase 2 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()

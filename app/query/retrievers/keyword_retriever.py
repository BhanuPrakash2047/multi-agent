"""
Keyword Retriever - Fast exact match and fuzzy search for code elements.
"""

import json
import logging
from typing import Dict, List, Optional, Set
from pathlib import Path
import re

logger = logging.getLogger(__name__)


class KeywordRetriever:
    """
    Fast keyword-based retrieval for exact matches.
    
    Indexes:
    - file_names: Quick lookup by filename
    - function_names: Functions/methods in each file
    - class_names: Classes defined in each file
    - keywords: Keywords from summaries
    - imports: Import statements
    """
    
    def __init__(self, metadata_path: str = "storage/metadata"):
        """
        Initialize keyword retriever and build indexes.
        
        Args:
            metadata_path: Path to metadata directory
        """
        self.metadata_path = Path(metadata_path)
        
        # Indexes
        self.file_index: Dict[str, str] = {}  # filename -> full path
        self.function_index: Dict[str, List[str]] = {}  # function -> [file paths]
        self.class_index: Dict[str, List[str]] = {}  # class -> [file paths]
        self.keyword_index: Dict[str, Set[str]] = {}  # keyword -> {file paths}
        self.import_index: Dict[str, List[str]] = {}  # module -> [file paths that import it]
        
        self._build_indexes()
    
    def _derive_path_from_json_filename(self, json_filename: str) -> str:
        """
        Derive the actual file path from the JSON filename.
        
        Example: agents_intent_agent.py.json -> agents/intent_agent.py
        """
        # Remove .json suffix
        if json_filename.endswith('.json'):
            base = json_filename[:-5]  # agents_intent_agent.py
        else:
            base = json_filename
        
        # The base name contains underscores that may represent folder separators
        # We need to figure out where to split
        # Strategy: Try different splits and see which makes sense
        
        # Check if there's only one underscore or none (simple case)
        underscore_count = base.count('_')
        if underscore_count == 0:
            return base  # e.g., config.py
        
        # For files like "config.py" -> config.py (no underscore)
        # For files like "main.py" -> main.py
        # For files like "agents_orchestrator.py" -> agents/orchestrator.py
        # For files like "agents_intent_agent.py" -> agents/intent_agent.py (NOT agents/intent/agent.py)
        
        # Split by underscores and try to match known folder patterns
        parts = base.split('_')
        
        # Known folder names in the project
        known_folders = {'agents', 'auth', 'graph', 'indexing', 'models', 'query', 
                        'rag', 'storage', 'tools', 'utils', 'app'}
        
        # Try to find where folder path ends and filename begins
        # First part is likely a folder
        if parts[0] in known_folders:
            folder = parts[0]
            rest = '_'.join(parts[1:])
            return f"{folder}/{rest}"
        else:
            # No known folder, might be root file
            return base.replace('_', '/')  # fallback
    
    def _build_indexes(self):
        """Build all keyword indexes from JSON summaries."""
        files_dir = self.metadata_path / "files"
        
        if not files_dir.exists():
            logger.warning(f"Files directory not found: {files_dir}")
            return
        
        for json_file in files_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Derive path from JSON filename (more reliable than identity.path)
                file_path = self._derive_path_from_json_filename(json_file.name)
                
                identity = data.get("identity", {})
                filename = identity.get("filename", Path(file_path).name)
                
                if not file_path:
                    continue
                
                # Index by filename
                self.file_index[filename.lower()] = file_path
                self.file_index[file_path.lower()] = file_path
                
                # Index functions from API contracts
                api = data.get("api_contracts", {})
                for func in api.get("public_functions", []):
                    func_lower = func.lower()
                    if func_lower not in self.function_index:
                        self.function_index[func_lower] = []
                    self.function_index[func_lower].append(file_path)
                
                # Index from execution flow entry points
                exec_flow = data.get("execution_flow", {})
                for entry in exec_flow.get("entry_points", []):
                    # Handle both string and dict formats
                    if isinstance(entry, dict):
                        entry_name = entry.get("name", "")
                    else:
                        entry_name = str(entry)
                    
                    entry_lower = entry_name.lower()
                    if entry_lower and entry_lower not in self.function_index:
                        self.function_index[entry_lower] = []
                    if entry_lower and file_path not in self.function_index.get(entry_lower, []):
                        self.function_index[entry_lower].append(file_path)
                
                # Index keywords
                for keyword in data.get("keywords", []):
                    kw_lower = keyword.lower()
                    if kw_lower not in self.keyword_index:
                        self.keyword_index[kw_lower] = set()
                    self.keyword_index[kw_lower].add(file_path)
                
                # Index imports/dependencies
                deps = data.get("dependencies", {})
                for internal in deps.get("internal_files", []):
                    mod_lower = internal.lower()
                    if mod_lower not in self.import_index:
                        self.import_index[mod_lower] = []
                    self.import_index[mod_lower].append(file_path)
                
                # Also index actual imports if available
                for imp in data.get("actual_imports", []):
                    if isinstance(imp, dict):
                        mod_name = imp.get("module", "").lower()
                    else:
                        mod_name = str(imp).lower()
                    if mod_name and mod_name not in self.import_index:
                        self.import_index[mod_name] = []
                    if mod_name and file_path not in self.import_index.get(mod_name, []):
                        self.import_index[mod_name].append(file_path)
                
            except Exception as e:
                logger.warning(f"Error indexing {json_file}: {e}")
        
        logger.info(f"✅ Keyword indexes built:")
        logger.info(f"   Files: {len(self.file_index)}")
        logger.info(f"   Functions: {len(self.function_index)}")
        logger.info(f"   Keywords: {len(self.keyword_index)}")
        logger.info(f"   Imports: {len(self.import_index)}")
    
    def find_file(self, name: str) -> Optional[str]:
        """
        Find file by exact name match.
        
        Args:
            name: Filename or path to search
            
        Returns:
            Full file path or None
        """
        name_lower = name.lower().strip()
        
        # Direct match
        if name_lower in self.file_index:
            return self.file_index[name_lower]
        
        # Partial match
        for key, path in self.file_index.items():
            if name_lower in key or key in name_lower:
                return path
        
        return None
    
    def find_function(self, func_name: str) -> List[str]:
        """
        Find files containing a function.
        Uses fuzzy matching for better recall.
        
        Args:
            func_name: Function name to search
            
        Returns:
            List of file paths
        """
        func_lower = func_name.lower().strip()
        
        # Direct exact match (case-insensitive)
        if func_lower in self.function_index:
            return self.function_index[func_lower]
        
        # Fuzzy matching - check for partial matches with scoring
        matches = []
        scored_matches = []
        
        for key, paths in self.function_index.items():
            # Calculate similarity score
            if func_lower in key:  # func in key
                score = len(func_lower) / len(key)  # Longer keys = lower score
                scored_matches.append((score, paths, key))
            elif key in func_lower:  # key in func (typo handling)
                score = len(key) / len(func_lower)
                scored_matches.append((score, paths, key))
            elif self._string_similarity(func_lower, key) > 0.6:  # String similarity
                similarity = self._string_similarity(func_lower, key)
                scored_matches.append((similarity, paths, key))
        
        # Sort by score (highest first) and collect results
        scored_matches.sort(key=lambda x: x[0], reverse=True)
        for score, paths, key in scored_matches[:5]:  # Top 5 matches
            logger.debug(f"  Function fuzzy match: '{func_lower}' ≈ '{key}' (score: {score:.2f})")
            matches.extend(paths)
        
        return list(set(matches))
    
    def     _string_similarity(self, s1: str, s2: str) -> float:
        """Calculate simple string similarity (Levenshtein-like)."""
        # Simple character overlap similarity
        len1, len2 = len(s1), len(s2)
        if max(len1, len2) == 0:
            return 1.0
        
        # Common characters
        common = sum(1 for c in s1 if c in s2)
        return common / max(len1, len2)
    
    def search_by_keyword(self, keyword: str) -> List[str]:
        """
        Search files by keyword - returns file paths.
        Alias for find_by_keyword for API consistency.
        
        Args:
            keyword: Keyword to search
            
        Returns:
            List of file paths
        """
        return self.find_by_keyword(keyword)
    
    def find_by_keyword(self, keyword: str) -> List[str]:
        """
        Find files matching a keyword.
        
        Args:
            keyword: Keyword to search
            
        Returns:
            List of file paths
        """
        kw_lower = keyword.lower().strip()
        
        matches = set()
        
        # Direct match
        if kw_lower in self.keyword_index:
            matches.update(self.keyword_index[kw_lower])
        
        # Partial matches
        for key, paths in self.keyword_index.items():
            if kw_lower in key or key in kw_lower:
                matches.update(paths)
        
        return list(matches)
    
    def find_importers(self, module_name: str) -> List[str]:
        """
        Find files that import a module.
        
        Args:
            module_name: Module name to search
            
        Returns:
            List of file paths that import this module
        """
        mod_lower = module_name.lower().strip()
        
        # Direct match
        if mod_lower in self.import_index:
            return self.import_index[mod_lower]
        
        # Partial match
        matches = []
        for key, paths in self.import_index.items():
            if mod_lower in key:
                matches.extend(paths)
        
        return list(set(matches))
    
    def search(self, query: str) -> Dict[str, List[str]]:
        """
        Multi-index search across all indexes.
        
        Args:
            query: Search query
            
        Returns:
            Dict with matches from each index
        """
        # Extract potential search terms
        terms = re.findall(r'\b\w+\b', query.lower())
        
        results = {
            "files": [],
            "functions": [],
            "keywords": [],
            "importers": []
        }
        
        for term in terms:
            # Skip common words
            if term in ["the", "a", "an", "is", "are", "what", "how", "where", "does", "do"]:
                continue
            
            # Search each index
            file_match = self.find_file(term)
            if file_match:
                results["files"].append(file_match)
            
            func_matches = self.find_function(term)
            results["functions"].extend(func_matches)
            
            kw_matches = self.find_by_keyword(term)
            results["keywords"].extend(kw_matches)
            
            import_matches = self.find_importers(term)
            results["importers"].extend(import_matches)
        
        # Deduplicate
        for key in results:
            results[key] = list(set(results[key]))
        
        return results
    
    def get_all_files(self) -> List[str]:
        """Get list of all indexed files."""
        return list(set(self.file_index.values()))

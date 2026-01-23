"""
Context Builder - Assembles hierarchical context from retrieved results.
"""

import json
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class ContextBuilder:
    """
    Builds structured context for LLM from retrieved information.
    
    Hierarchy:
    1. Repo summary (always included)
    2. Relevant folder summaries (1-3)
    3. Relevant file summaries (3-7)
    4. Dependency context (optional)
    5. Code snippets (optional)
    """
    
    # Token budget allocation (approximate)
    TOKEN_BUDGET = {
        "repo_summary": 400,
        "folder_summaries": 1500,
        "file_summaries": 4000,
        "dependencies": 1000,
        "code_snippets": 2000
    }
    
    def __init__(self, metadata_path: str = "storage/metadata"):
        """
        Initialize context builder.
        
        Args:
            metadata_path: Path to metadata directory
        """
        self.metadata_path = Path(metadata_path)
    
    def build_context(
        self,
        query: str,
        query_classification: Dict,
        vector_results: Dict,
        keyword_results: Dict,
        graph_results: Optional[Dict] = None
    ) -> Dict[str, str]:
        """
        Build complete context from retrieval results.
        
        Args:
            query: Original user query
            query_classification: Classification result with category/entities
            vector_results: Results from vector search
            keyword_results: Results from keyword search
            graph_results: Results from graph traversal (optional)
            
        Returns:
            Dict with context sections ready for LLM
        """
        context = {
            "repo_summary": "",
            "folder_summaries": "",
            "file_summaries": "",
            "dependencies": "",
            "code_snippets": ""
        }
        
        # 1. Always include repo summary
        context["repo_summary"] = self._build_repo_context(vector_results.get("repo"))
        
        # 2. Get relevant folders
        folder_matches = vector_results.get("folders", [])
        context["folder_summaries"] = self._build_folder_context(folder_matches[:3])
        
        # 3. Get relevant files - combine vector and keyword results
        file_matches = self._merge_file_results(
            vector_results.get("files", []),
            keyword_results,
            query_classification.get("entities", [])
        )
        logger.info(f"📂 File merge result: {len(file_matches)} files (sources: {[m.get('source') for m in file_matches[:5]]})")
        context["file_summaries"] = self._build_file_context(file_matches[:7])
        
        # 4. Add dependency context if relevant
        if query_classification.get("category") in ["dependency", "semantic"]:
            context["dependencies"] = self._build_dependency_context(
                file_matches[:3],
                graph_results
            )
        
        # 5. Add folder files context if available (from graph for structural queries)
        if graph_results.get("folder_files"):
            folder = graph_results.get("folder", "")
            folder_files = graph_results.get("folder_files", [])
            lines = [f"## Files in '{folder}' folder:"]
            for f in folder_files:
                lines.append(f"- `{f.get('path', '')}` ({f.get('file_type', 'unknown')})")
            context["folder_files"] = "\n".join(lines)
        
        return context
    
    def _build_repo_context(self, repo_summary: Optional[Dict]) -> str:
        """Format repository summary for context."""
        if not repo_summary:
            # Try to load from file
            repo_path = self.metadata_path / "folders" / "repo_summary.json"
            if repo_path.exists():
                with open(repo_path, 'r', encoding='utf-8') as f:
                    repo_summary = json.load(f)
        
        if not repo_summary:
            return "Repository summary not available."
        
        identity = repo_summary.get("identity", {})
        domains = repo_summary.get("domains", [])
        
        lines = [
            f"## Repository: {identity.get('name', 'Unknown')}",
            f"Architecture: {identity.get('architecture_pattern', 'Unknown')}",
            f"Total Files: {identity.get('total_files', 'Unknown')}",
            "",
            "### Domains:"
        ]
        
        for domain in domains:
            lines.append(f"- **{domain.get('name', '')}**: {domain.get('responsibility', '')}")
            lines.append(f"  Modules: {', '.join(domain.get('modules', []))}")
        
        lines.append("")
        lines.append(f"### Summary")
        lines.append(repo_summary.get("summary", ""))
        
        return "\n".join(lines)
    
    def _build_folder_context(self, folder_matches: List[Dict]) -> str:
        """Format folder summaries for context."""
        if not folder_matches:
            return ""
        
        sections = []
        
        for match in folder_matches:
            json_path = match.get("json_path", "")
            if not json_path:
                continue
            
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    folder_data = json.load(f)
                
                identity = folder_data.get("identity", {})
                contract = folder_data.get("module_contract", {})
                files_in = folder_data.get("files_in_folder", [])
                
                section = [
                    f"### Folder: {identity.get('folder_name', 'Unknown')}",
                    f"Type: {identity.get('module_type', 'Unknown')}",
                    f"Capability: {contract.get('capability', 'Unknown')}",
                    "",
                    "**Files:**"
                ]
                
                for file_info in files_in[:5]:
                    section.append(f"- `{file_info.get('name', '')}`: {file_info.get('responsibility', '')}")
                
                section.append("")
                section.append(f"**Summary:** {folder_data.get('summary', '')}")
                
                sections.append("\n".join(section))
                
            except Exception as e:
                logger.warning(f"Error loading folder {json_path}: {e}")
        
        return "\n\n".join(sections)
    
    def _build_file_context(self, file_matches: List[Dict]) -> str:
        """Format file summaries for context."""
        if not file_matches:
            return ""
        
        sections = []
        
        for match in file_matches:
            file_path = match.get("path", "")
            json_path = match.get("json_path", "")
            source = match.get("source", "unknown")
            
            if not json_path and file_path:
                # Try to construct json path
                clean_name = file_path.replace("/", "_").replace("\\", "_")
                if not clean_name.endswith(".json"):
                    clean_name += ".json"
                json_path = str(self.metadata_path / "files" / clean_name)
            
            if not json_path:
                logger.debug(f"⚠️ No json_path for file: {file_path}")
                continue
            
            try:
                json_path_obj = Path(json_path)
                if not json_path_obj.exists():
                    logger.debug(f"⚠️ JSON file not found: {json_path_obj} (source: {source}, file_path: {file_path})")
                    continue
                
                logger.debug(f"✅ Loading file context: {file_path} from {json_path_obj}")
                    
                with open(json_path_obj, 'r', encoding='utf-8') as f:
                    file_data = json.load(f)
                
                identity = file_data.get("identity", {})
                semantic = file_data.get("semantic_contract", {})
                api = file_data.get("api_contracts", {})
                exec_flow = file_data.get("execution_flow", {})
                
                section = [
                    f"### File: {identity.get('filename', 'Unknown')}",
                    f"Path: `{identity.get('path', '')}`",
                    f"Importance: {identity.get('importance_score', 'N/A')}/10",
                    "",
                    f"**Responsibility:** {semantic.get('primary_responsibility', 'Unknown')}",
                    f"**Design Intent:** {semantic.get('design_intent', 'Unknown')}",
                    f"**Design Pattern:** {semantic.get('design_pattern', 'Unknown')}",
                ]
                
                # API info
                public_funcs = api.get("public_functions", [])
                if public_funcs:
                    # Handle both string and dict formats
                    func_names = []
                    for f in public_funcs[:5]:
                        if isinstance(f, dict):
                            func_names.append(f.get("name", str(f)))
                        else:
                            func_names.append(str(f))
                    section.append(f"**Public Functions:** {', '.join(func_names)}")
                
                # Entry points
                entry_points = exec_flow.get("entry_points", [])
                if entry_points:
                    # Handle both string and dict formats
                    entry_names = []
                    for ep in entry_points[:3]:
                        if isinstance(ep, dict):
                            entry_names.append(ep.get("name", str(ep)))
                        else:
                            entry_names.append(str(ep))
                    section.append(f"**Entry Points:** {', '.join(entry_names)}")
                
                section.append("")
                section.append(f"**Summary:** {file_data.get('summary', '')}")
                
                sections.append("\n".join(section))
                logger.info(f"  ✅ Added file context: {file_path}")
                
            except Exception as e:
                logger.warning(f"Error loading file {json_path}: {e}")
        
        return "\n\n---\n\n".join(sections)
    
    def _merge_file_results(
        self,
        vector_files: List[Dict],
        keyword_results: Dict,
        entities: List[str]
    ) -> List[Dict]:
        """
        Merge and rank file results from multiple sources.
        
        Args:
            vector_files: Files from vector search
            keyword_results: Results from keyword search
            entities: Extracted entities from query
            
        Returns:
            Merged and ranked list of file matches
        """
        seen = set()
        merged = []
        
        def extract_path(item):
            """Extract path from string or dict."""
            if isinstance(item, dict):
                return item.get("path", "")
            return str(item) if item else ""
        
        # Priority 0: MATCHED FUNCTIONS - Highest priority!
        for func_item in keyword_results.get("functions", []):
            if isinstance(func_item, dict):
                func_path = func_item.get("path", "")
                func_name = func_item.get("name", "")
                if func_path and func_path not in seen:
                    seen.add(func_path)
                    merged.append({
                        "path": func_path,
                        "score": 0.99,
                        "source": "function_match",
                        "function": func_name
                    })
        
        # Priority 1: Direct entity matches from keyword search
        for entity in entities:
            entity_lower = entity.lower()
            for key in ["files", "keywords"]:
                for item in keyword_results.get(key, []):
                    path = extract_path(item)
                    if path and path not in seen:
                        seen.add(path)
                        merged.append({
                            "path": path,
                            "score": 0.95,
                            "source": "entity_match"
                        })
        
        # Priority 2: Vector search results
        for file_match in vector_files:
            path = file_match.get("path", "")
            if path and path not in seen:
                seen.add(path)
                merged.append({
                    "path": path,
                    "json_path": file_match.get("json_path", ""),
                    "score": file_match.get("score", 0.5),
                    "source": "vector"
                })
        
        # Priority 3: Keyword matches
        for key in ["keywords", "importers"]:
            for item in keyword_results.get(key, []):
                path = extract_path(item)
                if path and path not in seen:
                    seen.add(path)
                    merged.append({
                        "path": path,
                        "score": 0.6,
                        "source": "keyword"
                    })
        
        # Sort by score
        merged.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        return merged
    
    def _build_dependency_context(
        self,
        file_matches: List[Dict],
        graph_results: Optional[Dict]
    ) -> str:
        """Build dependency information context."""
        lines = ["### Dependencies"]
        
        # From graph results - handle dependency chain
        if graph_results:
            # Check for dependency chain (recursive traversal)
            chain = graph_results.get("dependency_chain")
            if chain:
                file_path = chain.get("file", "")
                lines.append(f"\n**Dependency Chain for `{file_path}`:**")
                
                imports = chain.get("imports", {})
                for depth in sorted(imports.keys()):
                    depth_label = "Direct imports" if depth == 1 else f"Level {depth} imports"
                    lines.append(f"\n*{depth_label}:*")
                    for dep in imports[depth]:
                        lines.append(f"- `{dep.get('path', '')}` ({dep.get('file_type', 'unknown')})")
                
                imported_by = chain.get("imported_by", [])
                if imported_by:
                    lines.append(f"\n*Files that import `{file_path}`:*")
                    for dep in imported_by[:5]:
                        lines.append(f"- `{dep.get('path', '')}`")
            
            # Simple dependencies (non-chain)
            deps = graph_results.get("dependencies", [])
            if deps:
                lines.append("\n**From Graph:**")
                for dep in deps[:5]:
                    relation = dep.get("relation", "related_to")
                    lines.append(f"- `{dep.get('path', '')}` ({relation})")
        
        # From file summaries
        for match in file_matches[:3]:
            path = match.get("path", "")
            json_path = match.get("json_path", "")
            
            if not json_path and path:
                clean_name = path.replace("/", "_").replace("\\", "_")
                if not clean_name.endswith(".json"):
                    clean_name += ".json"
                json_path = str(self.metadata_path / "files" / clean_name)
            
            if json_path:
                try:
                    json_path_obj = Path(json_path)
                    if json_path_obj.exists():
                        with open(json_path_obj, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        
                        deps = data.get("dependencies", {})
                        internal = deps.get("internal_files", [])
                        if internal:
                            lines.append(f"\n**{path} depends on:**")
                            for dep in internal[:3]:
                                lines.append(f"- `{dep}`")
                except:
                    pass
        
        return "\n".join(lines) if len(lines) > 1 else ""
    
    def format_for_llm(self, context: Dict[str, str]) -> str:
        """
        Format complete context as a single string for LLM.
        
        Args:
            context: Dict with context sections
            
        Returns:
            Formatted context string
        """
        parts = []
        
        if context.get("repo_summary"):
            parts.append("# Repository Overview")
            parts.append(context["repo_summary"])
        
        if context.get("folder_files"):
            parts.append("\n# Folder Contents")
            parts.append(context["folder_files"])
        
        if context.get("folder_summaries"):
            parts.append("\n# Relevant Modules")
            parts.append(context["folder_summaries"])
        
        if context.get("file_summaries"):
            parts.append("\n# Relevant Files")
            parts.append(context["file_summaries"])
        
        if context.get("dependencies"):
            parts.append("\n# Dependencies")
            parts.append(context["dependencies"])
        
        if context.get("code_snippets"):
            parts.append("\n# Code Snippets")
            parts.append(context["code_snippets"])
        
        formatted_context = "\n\n".join(parts)
        
        logger.info(f"📄 Context Builder: Assembled context with {len(parts)} sections.")
        logger.debug(f"DEBUG: Full context:{parts}")
        
        # Print entire context before sending to LLM
        print("\n" + "="*80)
        print("CONTEXT BEING SENT TO LLM")
        print("="*80)
        print(formatted_context)
        print("="*80)
        print(f"Total context length: {len(formatted_context)} characters / ~{len(formatted_context)//4} tokens")
        print("="*80 + "\n")
        
        return formatted_context

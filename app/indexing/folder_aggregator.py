"""
Folder Aggregator - Phase 3 implementation.
Aggregates file summaries into folder-level semantic objects (bottom-up approach).
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import hashlib

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)


class FolderAggregator:
    """Aggregates file summaries into folder-level summaries (bottom-up)"""

    def __init__(self, llm_client, storage_dir: str = "storage/metadata/folders"):
        """
        Initialize folder aggregator.

        Args:
            llm_client: LLM client (Groq)
            storage_dir: Directory to store folder summaries
        """
        self.llm = llm_client
        self.storage_dir = storage_dir
        self.cache_dir = os.path.join(storage_dir, ".cache")
        os.makedirs(storage_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self.folders_processed = 0
        self.folders_errors = 0
        self.repo_summary = None
        self.errors = []

    def _get_cache_key(self, folder_path: str) -> str:
        """Generate cache key for folder aggregation."""
        hash_obj = hashlib.sha256(folder_path.encode())
        return hash_obj.hexdigest()

    def _load_from_cache(self, folder_path: str) -> Optional[Dict[str, Any]]:
        """Load cached folder summary if exists."""
        cache_key = self._get_cache_key(folder_path)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r') as f:
                    logger.info(f"✅ Loaded from cache: {folder_path}")
                    return json.load(f)
            except Exception as e:
                logger.warning(f"⚠️  Could not load cache for {folder_path}: {e}")
        return None

    def _save_to_cache(self, folder_path: str, data: Dict[str, Any]) -> bool:
        """Save folder summary to cache."""
        cache_key = self._get_cache_key(folder_path)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        
        try:
            with open(cache_file, 'w') as f:
                json.dump(data, f, indent=2)
            return True
        except Exception as e:
            logger.warning(f"⚠️  Could not save cache for {folder_path}: {e}")
            return False

    def _load_file_summaries(self, folder_path: str) -> List[Dict[str, Any]]:
        """Load all file summaries for a folder."""
        summaries = []
        folder_name = Path(folder_path).name
        
        # Load from Phase 2 output
        metadata_files = Path("storage/metadata/files")
        if metadata_files.exists():
            for json_file in metadata_files.glob("*.json"):
                try:
                    with open(json_file) as f:
                        data = json.load(f)
                        # Check if file belongs to this folder
                        file_path = data.get("identity", {}).get("path", "")
                        if file_path.startswith(folder_name + "/") or file_path.startswith(folder_path):
                            summaries.append(data)
                except Exception as e:
                    logger.warning(f"⚠️  Error loading {json_file}: {e}")
        
        return summaries

    def aggregate_folder(self, folder_path: str, file_summaries: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Aggregate file summaries into folder-level summary.

        Args:
            folder_path: Path to folder (e.g., "agents", "auth")
            file_summaries: List of file-level summaries from Phase 2

        Returns:
            Folder-level summary dict or None on error
        """
        # Check cache first
        cached = self._load_from_cache(folder_path)
        if cached:
            return cached

        if not file_summaries:
            logger.warning(f"⚠️  No files found for folder: {folder_path}")
            return None

        logger.info(f"\n📁 Aggregating folder: {folder_path}")
        logger.info(f"   Files to aggregate: {len(file_summaries)}")

        try:
            # Prepare LLM prompt for folder aggregation
            file_info = []
            for summary in file_summaries:
                file_info.append({
                    "file": summary.get("identity", {}).get("path", ""),
                    "semantic_contract": summary.get("semantic_contract", {}),
                    "api_contracts": summary.get("api_contracts", {}),
                    "dependencies": summary.get("dependencies", {}),
                    "error_handling": summary.get("error_handling", {}),
                    "code_metrics": summary.get("code_metrics", {}),
                    "keywords": summary.get("keywords", [])
                })

            prompt = f"""Aggregate file-level summaries into a comprehensive FOLDER-LEVEL summary for: {folder_path}

Files in this folder (summaries):
{json.dumps(file_info, indent=2)}

Extract and return ONLY valid JSON with these 12 sections:

1. identity: path, folder_name, module_type (service_layer, data_layer, core_logic, integration, utility, infrastructure)
2. module_contract: capability, primary_responsibilities, entry_points, stability (high/medium/low), maturity (experimental/beta/production)
3. files_in_folder: array of name, role, responsibility for each file
4. aggregated_execution_flow: major_flows with name, steps, is_async, typical_latency_ms
5. cross_folder_dependencies: depends_on and depended_by arrays with folder, reason, criticality
6. concerns_aggregation: security, performance, error_handling, logging, maintainability each with coverage, file_responsibilities, aggregate_risk, recommendations
7. aggregated_data_models: entities array with name, used_by_files, operations, plus shared_structures
8. aggregated_api: public_exports array with name, type, files_involved, parameters, returns, authentication
9. semantic_understanding: module_purpose, design_pattern, implicit_contracts, key_design_decisions
10. risk_assessment: security_risks array, performance_risks, architectural_risks, mitigation strategies
11. keywords: array of 20-30 keywords aggregated from all files
12. summary: two to three sentences describing the folder's purpose, responsibilities, and position

Return ONLY valid JSON with all 12 sections. Be specific and factual based on file summaries."""

            # Call LLM
            logger.info(f"   📡 Calling LLM for folder aggregation...")
            response = self.llm.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a code analysis expert. Generate JSON responses only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=4096
            )
            
            response_text = response.choices[0].message.content
            
            if not response_text or not response_text.strip():
                error_msg = f"Empty response from LLM for folder: {folder_path}"
                logger.error(f"❌ {error_msg}")
                self.errors.append(error_msg)
                self.folders_errors += 1
                return None

            # Parse JSON response
            try:
                # Extract JSON from response
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                
                if start_idx == -1 or end_idx == 0:
                    error_msg = f"No JSON found in LLM response for folder: {folder_path}"
                    logger.error(f"❌ {error_msg}")
                    self.errors.append(error_msg)
                    self.folders_errors += 1
                    return None
                
                json_str = response_text[start_idx:end_idx]
                folder_summary = json.loads(json_str)
            except json.JSONDecodeError as e:
                error_msg = f"Invalid JSON in LLM response for folder {folder_path}: {e}"
                logger.error(f"❌ {error_msg}")
                self.errors.append(error_msg)
                self.folders_errors += 1
                return None

            # Save to cache
            self._save_to_cache(folder_path, folder_summary)

            # Save to file
            output_file = os.path.join(self.storage_dir, f"{Path(folder_path).name}.json")
            with open(output_file, 'w') as f:
                json.dump(folder_summary, f, indent=2)

            self.folders_processed += 1
            logger.info(f"   ✅ Folder summary saved: {output_file}")

            return folder_summary

        except Exception as e:
            error_msg = f"Error aggregating folder {folder_path}: {e}"
            logger.error(f"❌ {error_msg}")
            self.errors.append(error_msg)
            self.folders_errors += 1
            return None

    def compute_concern_matrix(
        self, file_summaries: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compute concern matrix for folder by aggregating file concerns.

        Args:
            file_summaries: File summaries in folder

        Returns:
            Concern matrix dictionary
        """
        concern_matrix = {
            "security": {"files": [], "keywords": []},
            "performance": {"files": [], "keywords": []},
            "logging": {"files": [], "keywords": []},
            "error_handling": {"files": [], "keywords": []}
        }

        for summary in file_summaries:
            file_path = summary.get("identity", {}).get("path", "")
            concerns = summary.get("concerns", [])
            
            for concern in concerns:
                if concern in concern_matrix:
                    if file_path not in concern_matrix[concern]["files"]:
                        concern_matrix[concern]["files"].append(file_path)

        return concern_matrix

    def detect_race_conditions(
        self, file_summaries: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Detect potential race conditions from file-level analysis.

        Args:
            file_summaries: File summaries in folder

        Returns:
            List of identified race conditions
        """
        race_conditions = []
        
        # Aggregate race conditions from file summaries
        for summary in file_summaries:
            races = summary.get("race_condition_analysis", [])
            race_conditions.extend(races)

        return race_conditions

    def aggregate_to_repo_level(self, folder_summaries: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Aggregate folder summaries to create repo-level summary.

        Args:
            folder_summaries: List of folder-level summaries

        Returns:
            Repo-level summary or None on error
        """
        if not folder_summaries:
            logger.error("❌ No folder summaries provided for repo aggregation")
            return None

        logger.info("\n🏢 Aggregating to REPO LEVEL...")
        logger.info(f"   Folders to aggregate: {len(folder_summaries)}")

        try:
            # Prepare folder info
            folder_info = []
            for summary in folder_summaries:
                folder_info.append({
                    "folder": summary.get("identity", {}).get("path", ""),
                    "capability": summary.get("module_contract", {}).get("capability", ""),
                    "responsibilities": summary.get("module_contract", {}).get("primary_responsibilities", []),
                    "dependencies": summary.get("dependencies", {}).get("internal_modules", [])
                })

            prompt = f"""You are analyzing an entire repository organization. Provided are summaries of all folders.

Folder Structure:
{json.dumps(folder_info, indent=2)}

Create a comprehensive REPO-LEVEL summary following this exact JSON structure:

{{
  "level": "repo",
  "identity": {{
    "name": "dupchat-multi-agent",
    "language_distribution": {{"Python": 100}},
    "total_files": 24,
    "architecture_pattern": "modular monolith | microservices | monolith"
  }},
  "domains": [
    {{
      "name": "Domain Name",
      "modules": ["folder1", "folder2"],
      "responsibility": "What this domain does"
    }}
  ],
  "cross_cutting_concerns": {{
    "security": {{
      "modules": ["folder1", "folder2"],
      "pattern": "How security is handled",
      "risk_level": "high|medium|low"
    }},
    "performance": {{
      "modules": [],
      "pattern": "...",
      "bottleneck": "..."
    }},
    "data_consistency": {{
      "modules": [],
      "pattern": "...",
      "risk": "..."
    }}
  }},
  "high_level_flows": [
    {{
      "name": "Flow name",
      "path": "folder1.func1 → folder2.func2 → folder3.func3"
    }}
  ],
  "architectural_style": "Description of architecture",
  "key_risks": [
    {{
      "type": "risk type",
      "location": "where",
      "description": "what"
    }}
  ],
  "summary": "2-3 sentence summary of repository architecture and key characteristics"
}}

IMPORTANT:
- Identify actual logical domains based on folder responsibilities
- Map real dependencies between folders
- Identify actual risks from folder concerns
- Be concise but complete
- Focus on architecture patterns and cross-cutting concerns"""

            logger.info(f"   📡 Calling LLM for repo aggregation...")
            response = self.llm.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a software architecture expert. Generate JSON responses only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=4096
            )
            
            response_text = response.choices[0].message.content

            if not response_text or not response_text.strip():
                error_msg = "Empty response from LLM for repo aggregation"
                logger.error(f"❌ {error_msg}")
                self.errors.append(error_msg)
                return None

            # Parse JSON response
            try:
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}') + 1
                
                if start_idx == -1 or end_idx == 0:
                    error_msg = "No JSON found in LLM response for repo aggregation"
                    logger.error(f"❌ {error_msg}")
                    self.errors.append(error_msg)
                    return None
                
                json_str = response_text[start_idx:end_idx]
                repo_summary = json.loads(json_str)
            except json.JSONDecodeError as e:
                error_msg = f"Invalid JSON in LLM response for repo aggregation: {e}"
                logger.error(f"❌ {error_msg}")
                self.errors.append(error_msg)
                return None

            # Save repo summary
            output_file = os.path.join(self.storage_dir, "repo_summary.json")
            with open(output_file, 'w') as f:
                json.dump(repo_summary, f, indent=2)

            self.repo_summary = repo_summary
            logger.info(f"   ✅ Repo summary saved: {output_file}")

            return repo_summary

        except Exception as e:
            error_msg = f"Error aggregating to repo level: {e}"
            logger.error(f"❌ {error_msg}")
            self.errors.append(error_msg)
            return None

    def get_status_report(self) -> Dict[str, Any]:
        """Get summary of aggregation process."""
        return {
            "folders_processed": self.folders_processed,
            "folders_errors": self.folders_errors,
            "total_errors": len(self.errors),
            "errors": self.errors,
            "repo_summary_complete": self.repo_summary is not None
        }

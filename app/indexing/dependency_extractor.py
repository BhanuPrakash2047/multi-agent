        
"""
PHASE 1.5: DEPENDENCY & CONCERN EXTRACTION
This module reads Phase 2 JSON files and creates semantic edges in Neo4j.
Extracts dependencies (DEPENDS_ON) and concerns (IMPLEMENTS_CONCERN).

Author: AI System
Version: 1.0.0
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Set, Optional, Tuple
from datetime import datetime

from app.storage.neo4j_connector import Neo4jConnector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DependencyExtractor:
    """
    Extracts semantic information from Phase 2 JSON files and creates
    DEPENDS_ON and IMPLEMENTS_CONCERN edges in Neo4j graph.
    
    Workflow:
    1. Read Phase 2 JSON file for each source file
    2. Extract internal_files → create DEPENDS_ON edges
    3. Extract external_libraries → create USES_LIBRARY edges
    4. Extract concerns → create concern nodes + IMPLEMENTS_CONCERN edges
    5. Update Neo4j graph
    """
    
    def __init__(self, metadata_dir: str):
        """
        Initialize DependencyExtractor.
        
        Args:
            metadata_dir: Path to storage/metadata/ directory
        """
        self.metadata_dir = Path(metadata_dir)
        self.files_dir = self.metadata_dir / "files"
        
        # Try to connect to Neo4j, but continue if unavailable
        self.neo4j = None
        self.neo4j_available = False
        try:
            self.neo4j = Neo4jConnector()
            self.neo4j_available = True
            logger.info("✅ Neo4j connected")
        except Exception as e:
            logger.warning(f"⚠️  Neo4j unavailable: {e}")
            logger.info("   Continuing without Neo4j (edges will be logged only)")
        
        # Statistics
        self.files_processed = 0
        self.depends_on_edges = 0
        self.concern_nodes = 0
        self.implements_concern_edges = 0
        self.library_nodes = 0
        self.errors = []
        self.extracted_data = {
            "concerns": [],
            "libraries": [],
            "dependencies": []
        }
        
        logger.info(f"DependencyExtractor initialized")
        logger.info(f"  Input directory: {self.files_dir}")
        
        # Cache Neo4j file paths for matching
        self._neo4j_file_paths = None
    
    def _get_neo4j_file_paths(self) -> Set[str]:
        """Get all file paths from Neo4j (cached)."""
        if self._neo4j_file_paths is None:
            self._neo4j_file_paths = set()
            if self.neo4j_available:
                try:
                    with self.neo4j.session() as session:
                        result = session.run("MATCH (f:File) RETURN f.path as path")
                        self._neo4j_file_paths = set(record["path"] for record in result)
                except Exception as e:
                    logger.warning(f"Could not fetch Neo4j paths: {e}")
        return self._neo4j_file_paths
    
    def _find_matching_neo4j_path(self, encoded_filename: str) -> str:
        """
        Find the Neo4j file path that matches the encoded JSON filename.
        
        Args:
            encoded_filename: e.g., "agents_intent_agent.py"
            
        Returns:
            Matching Neo4j path like "agents/intent_agent.py"
        """
        neo4j_paths = self._get_neo4j_file_paths()
        
        # Try converting different numbers of underscores to /
        # agents_intent_agent.py could be:
        #   agents/intent_agent.py (correct)
        #   agents/intent/agent.py (wrong)
        
        underscores = [i for i, c in enumerate(encoded_filename) if c == '_']
        
        # Try replacing 1, 2, etc underscores with /
        for num_to_replace in range(1, len(underscores) + 1):
            # Try replacing the first N underscores
            test_path = encoded_filename
            replaced = 0
            for idx in underscores:
                if replaced >= num_to_replace:
                    break
                # Replace this underscore with /
                test_path = test_path[:idx - replaced] + '/' + test_path[idx + 1 - replaced:]
                replaced += 1
            
            if test_path in neo4j_paths:
                return test_path
        
        # Fallback: replace first underscore only
        parts = encoded_filename.split('_', 1)
        if len(parts) == 2:
            return parts[0] + '/' + parts[1]
        return encoded_filename
    
    def get_source_file_path(self, json_filename: str) -> str:
        """
        Convert JSON filename back to original source file path.
        Example:
            app_agents_intent_agent.json → app/agents/intent_agent.py
        """
        # Remove .json extension
        clean_name = json_filename.replace(".json", "")
        # Replace underscores with path separators (first 2 are path, rest are in filename)
        parts = clean_name.split("_")
        
        if len(parts) >= 3:
            # Reconstruct: app_agents_intent_agent → app/agents/intent_agent
            path = "/".join(parts[:-1]) + "/" + parts[-1] + ".py"
        else:
            path = "/".join(parts) + ".py"
        
        return path
    
    def extract_dependencies(self, json_data: Dict) -> Tuple[List[str], List[str]]:
        """
        Extract internal and external dependencies from JSON.
        
        Returns:
            Tuple of (internal_files, external_libraries)
        """
        dependencies = json_data.get("dependencies", {})
        
        # Handle both old format (internal_files as list of strings) 
        # and new format (internal as list of objects with module field)
        internal_raw = dependencies.get("internal", dependencies.get("internal_files", []))
        external_raw = dependencies.get("external", dependencies.get("external_libraries", []))
        
        # Convert to file paths
        internal_files = []
        for item in internal_raw:
            if isinstance(item, dict):
                # New format: {"module": "app.models.state", ...}
                module = item.get("module", "")
                # Convert module path to file path: app.models.state -> models/state.py
                if module.startswith("app."):
                    module = module[4:]  # Remove "app." prefix
                file_path = module.replace(".", "/") + ".py"
                internal_files.append(file_path)
            else:
                # Old format: direct file path string
                internal_files.append(str(item))
        
        # Extract library names
        external_libs = []
        for item in external_raw:
            if isinstance(item, dict):
                # New format: {"module": "langchain", ...}
                lib_name = item.get("module", "").split(".")[0]  # Get top-level module
                if lib_name:
                    external_libs.append(lib_name)
            else:
                external_libs.append(str(item))
        
        return internal_files, list(set(external_libs))
    
    def extract_concerns(self, json_data: Dict) -> Dict[str, Dict]:
        """
        Extract concerns (security, performance, logging, error_handling).
        
        Returns:
            Dict with concern type as key and details as value
        """
        concerns = json_data.get("concerns", {})
        return {
            "security": concerns.get("security", {}),
            "performance": concerns.get("performance", {}),
            "logging": concerns.get("logging", {}),
            "error_handling": concerns.get("error_handling", {})
        }
    
    def create_concern_nodes(self) -> int:
        """
        Create Concern nodes in Neo4j (only once).
        
        Returns:
            Number of concern nodes created
        """
        if not self.neo4j_available:
            logger.info("⏭️  Skipping concern nodes (Neo4j unavailable)")
            return 0
        
        concern_types = ["security", "performance", "logging", "error_handling"]
        
        query = """
        WITH $concern_types AS concern_types
        UNWIND concern_types AS concern_type
        MERGE (c:Concern {name: concern_type, type: concern_type})
        RETURN COUNT(c) as created
        """
        
        try:
            with self.neo4j.session() as session:
                result = session.run(query, concern_types=concern_types)
                created = result.single()["created"]
                logger.info(f"✅ Created {created} concern nodes")
                return created
        except Exception as e:
            logger.error(f"❌ Error creating concern nodes: {e}")
            self.errors.append(("Concern nodes", str(e)))
            return 0
    
    def create_depends_on_edges(self, source_file: str, target_files: List[str]) -> int:
        """
        Create DEPENDS_ON edges between files.
        
        Args:
            source_file: File that has dependencies
            target_files: Files it depends on
            
        Returns:
            Number of edges created
        """
        if not target_files:
            return 0
        
        if not self.neo4j_available:
            # Still track but don't create edges
            self.depends_on_edges += len(target_files)
            self.extracted_data["dependencies"].extend([
                {"source": source_file, "target": t} for t in target_files
            ])
            return len(target_files)
        
        # Normalize paths to handle both "app/..." and "..." formats
        # Neo4j File nodes store paths WITHOUT "app/" prefix (e.g., "agents/intent_agent.py")
        normalized_targets = []
        for target in target_files:
            # Remove "app/" prefix if present to match Neo4j File node paths
            if target.startswith("app/"):
                target = target[4:]  # Remove "app/" prefix
            normalized_targets.append(target)
        
        # Also normalize source file (remove "app/" prefix)
        normalized_source = source_file
        if normalized_source.startswith("app/"):
            normalized_source = normalized_source[4:]  # Remove "app/" prefix
        
        query = """
        MATCH (source:File {path: $source_path})
        UNWIND $target_paths AS target_path
        MATCH (target:File {path: target_path})
        MERGE (source)-[r:DEPENDS_ON]->(target)
        SET r.created_at = datetime()
        RETURN COUNT(r) as created
        """
        
        try:
            with self.neo4j.session() as session:
                result = session.run(
                    query,
                    source_path=normalized_source,
                    target_paths=normalized_targets
                )
                created = result.single()["created"]
                self.depends_on_edges += created
                return created
        except Exception as e:
            logger.warning(f"⚠️  Could not create DEPENDS_ON for {source_file}: {e}")
            return 0
    
    def create_implements_concern_edges(
        self, source_file: str, concerns: Dict[str, Dict]
    ) -> int:
        """
        Create IMPLEMENTS_CONCERN edges from file to concern nodes.
        
        Args:
            source_file: File that implements concerns
            concerns: Dict of {concern_type: details}
            
        Returns:
            Number of edges created
        """
        total_created = 0
        
        for concern_type, details in concerns.items():
            if not details or not any(details.values()):
                continue  # Skip empty concerns
            
            if not self.neo4j_available:
                total_created += 1
                self.implements_concern_edges += 1
                self.extracted_data["concerns"].append({
                    "source": source_file,
                    "concern_type": concern_type,
                    "details": details
                })
                continue
            
            query = """
            MATCH (source:File {path: $source_path})
            MATCH (concern:Concern {type: $concern_type})
            MERGE (source)-[r:IMPLEMENTS_CONCERN]->(concern)
            SET r.details = $details,
                r.created_at = datetime()
            RETURN COUNT(r) as created
            """
            
            try:
                with self.neo4j.session() as session:
                    result = session.run(
                        query,
                        source_path=source_file,
                        concern_type=concern_type,
                        details=json.dumps(details)
                    )
                    created = result.single()["created"]
                    total_created += created
                    self.implements_concern_edges += created
            except Exception as e:
                logger.warning(f"⚠️  Could not create IMPLEMENTS_CONCERN for {source_file}/{concern_type}: {e}")
        
        return total_created
    
    def create_library_nodes(self, libraries: List[str]) -> int:
        """
        Create Library nodes for external dependencies.
        
        Args:
            libraries: List of library names
            
        Returns:
            Number of library nodes created
        """
        if not libraries:
            return 0
        
        if not self.neo4j_available:
            self.library_nodes += len(set(libraries))
            self.extracted_data["libraries"].extend(list(set(libraries)))
            return len(set(libraries))
        
        query = """
        UNWIND $library_names AS lib_name
        MERGE (lib:Library {name: lib_name})
        RETURN COUNT(lib) as created
        """
        
        try:
            with self.neo4j.session() as session:
                result = session.run(query, library_names=libraries)
                created = result.single()["created"]
                self.library_nodes += created
                return created
        except Exception as e:
            logger.warning(f"⚠️  Could not create library nodes: {e}")
            return 0
    
    def create_uses_library_edges(self, source_file: str, libraries: List[str]) -> int:
        """
        Create USES_LIBRARY edges from file to library nodes.
        
        Args:
            source_file: File using libraries
            libraries: List of library names
            
        Returns:
            Number of edges created
        """
        if not libraries:
            return 0
        
        if not self.neo4j_available:
            return len(libraries)
        
        query = """
        MATCH (source:File {path: $source_path})
        UNWIND $library_names AS lib_name
        MERGE (lib:Library {name: lib_name})
        MERGE (source)-[r:USES_LIBRARY]->(lib)
        SET r.created_at = datetime()
        RETURN COUNT(r) as created
        """
        
        try:
            with self.neo4j.session() as session:
                result = session.run(
                    query,
                    source_path=source_file,
                    library_names=libraries
                )
                created = result.single()["created"]
                return created
        except Exception as e:
            logger.warning(f"⚠️  Could not create USES_LIBRARY for {source_file}: {e}")
            return 0
    
    def process_file(self, json_path: Path) -> bool:
        """
        Process single Phase 2 JSON file.
        
        Args:
            json_path: Path to JSON file
            
        Returns:
            True if successful
        """
        try:
            # Load JSON
            with open(json_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)
            
            # Get source file path - derive from filename
            # JSON filename format: agents_intent_agent.py.json
            # Neo4j paths: agents/intent_agent.py
            # The tricky part: only folder separators are encoded as _, not underscores in filenames
            
            json_filename = json_path.name
            # Remove .json suffix
            if json_filename.endswith('.py.json'):
                source_file = json_filename[:-5]  # Remove .json, keep .py
            else:
                source_file = json_filename.replace('.json', '')
            
            # Try to find matching path in Neo4j by testing different underscore->/ conversions
            # Strategy: Try converting first N underscores to /, find the one that matches
            if self.neo4j_available:
                source_file = self._find_matching_neo4j_path(source_file)
            else:
                # Fallback: just replace first underscore(s) based on common patterns
                # Most files are in 1-level deep folders
                parts = source_file.split('_', 1)
                if len(parts) == 2:
                    source_file = parts[0] + '/' + parts[1]
            
            logger.info(f"📊 Processing: {source_file}")
            
            # Extract and create dependencies
            internal_files, external_libs = self.extract_dependencies(json_data)
            
            if internal_files:
                created = self.create_depends_on_edges(source_file, internal_files)
                logger.info(f"   ✅ DEPENDS_ON: {created} edges")
            
            # Create library nodes and edges
            if external_libs:
                self.create_library_nodes(external_libs)
                created = self.create_uses_library_edges(source_file, external_libs)
                logger.info(f"   ✅ USES_LIBRARY: {created} edges")
            
            # Extract and create concerns
            concerns = self.extract_concerns(json_data)
            created = self.create_implements_concern_edges(source_file, concerns)
            if created:
                logger.info(f"   ✅ IMPLEMENTS_CONCERN: {created} edges")
            
            self.files_processed += 1
            return True
        
        except Exception as e:
            logger.error(f"❌ Error processing {json_path}: {e}")
            self.errors.append((json_path.name, str(e)))
            return False
    
    def run_batch(self) -> Dict:
        """
        Process all Phase 2 JSON files.
        
        Returns:
            Summary report
        """
        logger.info("\n" + "="*70)
        logger.info("PHASE 1.5: DEPENDENCY & CONCERN EXTRACTION - STARTING")
        logger.info("="*70)
        
        # Verify input directory exists
        if not self.files_dir.exists():
            logger.error(f"❌ Phase 2 output not found: {self.files_dir}")
            logger.info("Run Phase 2 first: python run_phase_2.py --all")
            return {"status": "failed", "errors": ["Phase 2 output not found"]}
        
        # Create concern nodes (only once)
        logger.info("\n1️⃣  Creating concern nodes...")
        self.create_concern_nodes()
        
        # Get all JSON files
        json_files = sorted(self.files_dir.glob("*.json"))
        logger.info(f"\n2️⃣  Processing {len(json_files)} Phase 2 files...\n")
        
        for idx, json_path in enumerate(json_files, 1):
            logger.info(f"[{idx}/{len(json_files)}]")
            self.process_file(json_path)
        
        # Generate report
        report = {
            "status": "success" if len(self.errors) == 0 else "partial",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "neo4j_available": self.neo4j_available,
            "statistics": {
                "files_processed": self.files_processed,
                "depends_on_edges": self.depends_on_edges,
                "implements_concern_edges": self.implements_concern_edges,
                "library_nodes": self.library_nodes,
                "errors": len(self.errors)
            },
            "errors": self.errors,
            "extracted_data": self.extracted_data if not self.neo4j_available else None
        }
        
        logger.info("\n" + "="*70)
        logger.info("PHASE 1.5: COMPLETE")
        logger.info("="*70)
        logger.info(f"\n📊 SUMMARY:")
        logger.info(f"   Files processed: {self.files_processed}")
        logger.info(f"   DEPENDS_ON edges: {self.depends_on_edges}")
        logger.info(f"   IMPLEMENTS_CONCERN edges: {self.implements_concern_edges}")
        logger.info(f"   Library nodes: {self.library_nodes}")
        logger.info(f"   Errors: {len(self.errors)}")
        logger.info(f"   Neo4j available: {self.neo4j_available}")
        
        if not self.neo4j_available:
            logger.info(f"\n⚠️  Neo4j was unavailable. Data was extracted and logged.")
            logger.info(f"   When Neo4j is available, run Phase 1.5 again to create edges.")
        
        if self.errors:
            logger.info(f"\n❌ ERRORS ({len(self.errors)}):")
            for file_name, error in self.errors:
                logger.info(f"   - {file_name}: {error}")
        
        return report


def main():
    """Main entry point for Phase 1.5."""
    from app.config import settings
    
    logger.info("Phase 1.5: Dependency & Concern Extraction")
    
    try:
        extractor = DependencyExtractor(settings.METADATA_STORAGE_PATH)
        report = extractor.run_batch()
        
        logger.info(f"\nReport: {json.dumps(report, indent=2)}")
        
        # Save report
        report_path = Path(settings.METADATA_STORAGE_PATH) / "phase_1_5_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"\n📄 Report saved: {report_path}")
        
    except Exception as e:
        logger.error(f"Phase 1.5 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()

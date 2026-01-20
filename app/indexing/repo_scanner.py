"""
PHASE 0: REPOSITORY INGESTION
This module scans the repository to create a reproducible, hashable inventory
of every file. Produces scan_results.json with file metadata including content hashes.

Author: AI System
Version: 1.0.0
"""

import os
import hashlib
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Set
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RepoScanner:
    """
    Scans a repository and creates a manifest with file metadata.
    
    Responsibilities:
    - Walk entire directory tree
    - Extract: path, language, size, hash
    - Respect ignore patterns
    - Generate reproducible manifest
    """
    
    # Default ignore patterns
    DEFAULT_IGNORE_PATTERNS = {
        # Python
        "__pycache__",
        "*.pyc",
        ".pytest_cache",
        "*.egg-info",
        ".eggs",
        
        # Virtual environments
        "venv",
        "virtualenv",
        "env",
        ".venv",
        "multi-agent",  # User's local venv
        
        # Node.js
        "node_modules",
        "npm-debug.log",
        ".npm",
        
        # Java
        "target",
        ".gradle",
        "build",
        "out",
        ".m2",
        
        # Go
        "vendor",
        "bin",
        
        # Build/Dist
        "dist",
        "build",
        "site-packages",
        
        # VCS
        ".git",
        ".gitignore",
        ".github",
        ".svn",
        ".hg",
        
        # IDEs
        ".vscode",
        ".idea",
        "*.sublime-project",
        "*.sublime-workspace",
        ".vs",
        
        # OS
        ".DS_Store",
        "Thumbs.db",
        ".directory",
        
        # Secrets
        ".env",
        ".env.local",
        ".env.*.local",
        "*.key",
        "*.pem",
        
        # Docker
        ".dockerignore",
        
        # Others
        "storage",  # Your data storage
        "logs",
        "tmp",
        "temp",
    }
    
    # Language detection by extension
    LANGUAGE_MAP = {
        ".py": "python",
        ".java": "java",
        ".class": "java",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".go": "go",
        ".jsx": "react",
        ".tsx": "react",
        ".sql": "sql",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".json": "json",
        ".xml": "xml",
        ".html": "html",
        ".css": "css",
        ".scss": "scss",
        ".md": "markdown",
        ".txt": "text",
        ".sh": "shell",
        ".bash": "shell",
        ".dockerfile": "dockerfile",
    }
    
    def __init__(
        self,
        repo_root: str,
        ignore_patterns: Optional[Set[str]] = None,
        output_dir: Optional[str] = None
    ):
        """
        Initialize the repo scanner.
        
        Args:
            repo_root: Root directory to scan
            ignore_patterns: Set of patterns to ignore (uses defaults if None)
            output_dir: Where to save scan_results.json
        """
        self.repo_root = Path(repo_root).resolve()
        self.ignore_patterns = ignore_patterns or self.DEFAULT_IGNORE_PATTERNS
        self.output_dir = Path(output_dir) if output_dir else self.repo_root.parent / "storage" / "metadata" / "scan"
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"RepoScanner initialized")
        logger.info(f"  Root: {self.repo_root}")
        logger.info(f"  Output: {self.output_dir}")
    
    def _should_ignore(self, path: Path) -> bool:
        """
        Check if path matches any ignore pattern.
        
        Args:
            path: Path to check
            
        Returns:
            True if should ignore, False otherwise
        """
        path_str = str(path)
        
        for pattern in self.ignore_patterns:
            # Check if pattern is in any part of the path
            if pattern in path_str:
                return True
            
            # Check for exact name match (without wildcards)
            if path.name == pattern:
                return True
            
            # Check with wildcard expansion
            if pattern.startswith("*") and path_str.endswith(pattern.lstrip("*")):
                return True
        
        return False
    
    def _get_file_language(self, path: Path) -> str:
        """
        Detect file language from extension.
        
        Args:
            path: File path
            
        Returns:
            Language name or "unknown"
        """
        extension = path.suffix.lower()
        
        # Handle .dockerfile as special case
        if path.name.lower() == "dockerfile":
            return "dockerfile"
        
        return self.LANGUAGE_MAP.get(extension, "unknown")
    
    def _compute_file_hash(self, file_path: Path) -> str:
        """
        Compute SHA-256 hash of file content.
        
        Args:
            file_path: Path to file
            
        Returns:
            SHA-256 hash as hex string
        """
        sha256_hash = hashlib.sha256()
        
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except (IOError, OSError) as e:
            logger.warning(f"Could not hash {file_path}: {e}")
            return ""
    
    def _infer_file_type(self, path: Path, language: str) -> str:
        """
        Infer file type from path and language.
        
        Args:
            path: File path
            language: Detected language
            
        Returns:
            File type: agent|service|config|util|test|model|database
        """
        path_str = str(path).lower()
        name_lower = path.name.lower()
        
        # Test files
        if "test" in path_str:
            return "test"
        
        # Config files
        if any(x in name_lower for x in ["config", "settings", "env", "yaml", "yml", "toml", "json"]):
            return "config"
        
        # Agent/Orchestrator files
        if any(x in path_str for x in ["agent", "orchestrator"]):
            return "agent"
        
        # Service files
        if any(x in path_str for x in ["service", "handler", "processor"]):
            return "service"
        
        # Database/Model files
        if any(x in path_str for x in ["model", "database", "schema"]):
            return "model"
        
        # Utility files
        if any(x in path_str for x in ["util", "helper", "constant", "decorator"]):
            return "util"
        
        # Special cases
        if name_lower in ["__init__.py", "main.py", "app.py"]:
            return "config"
        
        return "util"
    
    def scan(self) -> Dict:
        """
        Scan the repository and build manifest.
        
        Returns:
            Manifest dictionary with all file metadata
        """
        logger.info("Starting repository scan...")
        
        files = []
        file_count = 0
        languages_found = set()
        file_types_found = {}
        total_size = 0
        
        # Walk the directory tree
        for root, dirs, filenames in os.walk(self.repo_root):
            root_path = Path(root)
            
            # Filter directories based on ignore patterns
            dirs[:] = [d for d in dirs if not self._should_ignore(root_path / d)]
            
            # Process files
            for filename in filenames:
                file_path = root_path / filename
                
                # Skip ignored files
                if self._should_ignore(file_path):
                    continue
                
                try:
                    # Get file stats
                    stat = file_path.stat()
                    size_bytes = stat.st_size
                    
                    # Skip empty files
                    if size_bytes == 0:
                        continue
                    
                    # Detect language
                    language = self._get_file_language(file_path)
                    languages_found.add(language)
                    
                    # Compute hash
                    file_hash = self._compute_file_hash(file_path)
                    if not file_hash:
                        continue
                    
                    # Infer file type
                    file_type = self._infer_file_type(file_path, language)
                    file_types_found[file_type] = file_types_found.get(file_type, 0) + 1
                    
                    # Relative path from root
                    relative_path = file_path.relative_to(self.repo_root)
                    
                    # Create file record
                    file_record = {
                        "path": str(relative_path).replace("\\", "/"),
                        "name": filename,
                        "language": language,
                        "size_bytes": size_bytes,
                        "hash": file_hash,
                        "file_type": file_type,
                        "last_modified": datetime.fromtimestamp(stat.st_mtime).isoformat()
                    }
                    
                    files.append(file_record)
                    total_size += size_bytes
                    file_count += 1
                    
                    if file_count % 10 == 0:
                        logger.info(f"  Scanned {file_count} files...")
                
                except (OSError, IOError) as e:
                    logger.warning(f"Skipped {file_path}: {e}")
                    continue
        
        # Build manifest
        manifest = {
            "metadata": {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "root_path": str(self.repo_root),
                "total_files": file_count,
                "total_size_bytes": total_size,
                "languages": sorted(list(languages_found)),
                "phase": "0",
                "version": "1.0"
            },
            "files": sorted(files, key=lambda x: x["path"]),
            "statistics": {
                "by_language": dict(sorted({
                    lang: sum(1 for f in files if f["language"] == lang)
                    for lang in languages_found
                }.items())),
                "by_type": dict(sorted(file_types_found.items())),
                "total_size_bytes": total_size,
                "total_files": file_count
            }
        }
        
        logger.info(f"Repository scan complete!")
        logger.info(f"  Total files: {file_count}")
        logger.info(f"  Total size: {total_size / 1024:.2f} KB")
        logger.info(f"  Languages: {', '.join(sorted(languages_found))}")
        logger.info(f"  File types: {file_types_found}")
        
        return manifest
    
    def save_manifest(self, manifest: Dict) -> Path:
        """
        Save manifest to JSON file.
        
        Args:
            manifest: Manifest dictionary
            
        Returns:
            Path to saved file
        """
        output_path = self.output_dir / "scan_results.json"
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Manifest saved to {output_path}")
        return output_path
    
    def run(self) -> Path:
        """
        Execute full scan and save manifest.
        
        Returns:
            Path to scan_results.json
        """
        manifest = self.scan()
        return self.save_manifest(manifest)


def main():
    """Main entry point for Phase 0."""
    from app.config import settings
    
    # Setup scanner
    scanner = RepoScanner(
        repo_root=str(Path(__file__).parent.parent),  # /app directory
        output_dir=settings.METADATA_STORAGE_PATH
    )
    
    # Run scan
    output_path = scanner.run()
    logger.info(f"\n✅ Phase 0 complete: {output_path}")
    
    return output_path


if __name__ == "__main__":
    main()

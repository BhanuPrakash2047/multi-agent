#!/usr/bin/env python3
"""
PHASE 2 EXECUTION SCRIPT
Runs file-level LLM indexing on all files in the repository.

Usage:
    python run_phase_2.py              # Index first 3 files (test)
    python run_phase_2.py --all        # Index all files
    python run_phase_2.py --limit 10   # Index first 10 files
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.indexing.file_indexer import FileIndexer
from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Execute Phase 2."""
    
    print("\n" + "="*70)
    print("PHASE 2: FILE-LEVEL LLM INDEXING")
    print("="*70)
    
    # Parse arguments
    all_files = "--all" in sys.argv
    limit = None
    
    for arg in sys.argv[1:]:
        if arg.startswith("--limit="):
            limit = int(arg.split("=")[1])
            break
    
    # Default to 3 for testing
    if not all_files and limit is None:
        limit = 3
        print("\n📝 Running in TEST MODE (first 3 files)")
        print("   Use: python run_phase_2.py --all    to index all files")
        print("   Use: python run_phase_2.py --limit=10 to index first 10 files")
    
    if all_files:
        print("\n📝 Running in FULL MODE (all files)")
    
    print()
    
    # Verify Phase 0 output exists
    scan_results_path = Path(settings.METADATA_STORAGE_PATH) / "scan_results.json"
    
    if not scan_results_path.exists():
        logger.error(f"❌ Phase 0 output not found: {scan_results_path}")
        logger.info("Run Phase 0 first using: python -m app.indexing.repo_scanner")
        return 1
    
    try:
        # Initialize FileIndexer
        logger.info(f"Initializing FileIndexer...")
        logger.info(f"  Scan results: {scan_results_path}")
        logger.info(f"  Output dir: {settings.METADATA_STORAGE_PATH}/files/")
        
        indexer = FileIndexer(
            scan_results_path=str(scan_results_path),
            output_dir=settings.METADATA_STORAGE_PATH
        )
        
        logger.info(f"\n✅ Ready to index {len(indexer.files)} files")
        logger.info(f"   Memory available: Check Groq API quota")
        
        # Run indexing
        report = indexer.run_batch(limit=limit)
        
        # Save report
        report_path = Path(settings.METADATA_STORAGE_PATH) / "phase_2_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"\n📊 Report saved: {report_path}")
        
        # Return exit code based on status
        return 0 if report["statistics"]["failed"] == 0 else 1
    
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Interrupted by user")
        return 130
    
    except Exception as e:
        logger.error(f"❌ Phase 2 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())

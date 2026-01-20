#!/usr/bin/env python3
"""
PHASE 1.5 EXECUTION SCRIPT
Extracts dependencies and concerns from Phase 2 JSON files.
Creates DEPENDS_ON and IMPLEMENTS_CONCERN edges in Neo4j.

Usage:
    python run_phase_1_5.py
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.indexing.dependency_extractor import DependencyExtractor
from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Execute Phase 1.5."""
    
    print("\n" + "="*70)
    print("PHASE 1.5: DEPENDENCY & CONCERN EXTRACTION")
    print("="*70)
    
    # Verify Phase 2 output exists
    files_dir = Path(settings.METADATA_STORAGE_PATH) / "files"
    
    if not files_dir.exists():
        logger.error(f"❌ Phase 2 output not found: {files_dir}")
        logger.info("Run Phase 2 first using: python run_phase_2.py --all")
        return 1
    
    # Count files
    json_files = list(files_dir.glob("*.json"))
    logger.info(f"Found {len(json_files)} Phase 2 JSON files")
    
    if not json_files:
        logger.error("❌ No Phase 2 JSON files found")
        return 1
    
    try:
        # Initialize extractor
        logger.info(f"Connecting to Neo4j...")
        extractor = DependencyExtractor(settings.METADATA_STORAGE_PATH)
        
        # Run extraction
        logger.info(f"Starting dependency extraction...\n")
        report = extractor.run_batch()
        
        # Save report
        report_path = Path(settings.METADATA_STORAGE_PATH) / "phase_1_5_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"\n📄 Report saved: {report_path}")
        
        # Return exit code based on status
        return 0 if report["statistics"]["errors"] == 0 else 1
    
    except KeyboardInterrupt:
        logger.warning("\n⚠️  Interrupted by user")
        return 130
    
    except Exception as e:
        logger.error(f"❌ Phase 1.5 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())

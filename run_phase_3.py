#!/usr/bin/env python3
"""
Phase 3: Folder Level Aggregation
Aggregates file-level summaries (Phase 2) into folder-level summaries (bottom-up).
Then aggregates folder summaries to repo level.

Process:
1. Load Phase 2 file summaries
2. Group by folder
3. For each leaf folder: aggregate to folder-level summary using LLM
4. Aggregate all folder summaries to repo-level summary
5. Save all outputs with caching

Error handling: Stops on error with helpful messages; uses cache to avoid re-processing.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict
from datetime import datetime

from groq import Groq
from app.indexing.folder_aggregator import FolderAggregator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s:%(name)s:%(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def load_phase_2_files() -> Dict[str, List[Dict[str, Any]]]:
    """Load all Phase 2 file summaries grouped by folder."""
    files_by_folder = defaultdict(list)
    metadata_files = Path("storage/metadata/files")
    
    if not metadata_files.exists():
        logger.error("❌ Phase 2 output not found. Run Phase 2 first.")
        return {}
    
    file_count = 0
    for json_file in sorted(metadata_files.glob("*.json")):
        try:
            with open(json_file) as f:
                data = json.load(f)
                file_path = data.get("identity", {}).get("path", "")
                
                if file_path:
                    # Extract folder (first component before /)
                    parts = file_path.split("/")
                    if len(parts) > 1:
                        folder = parts[0]
                    else:
                        folder = "root"
                    
                    files_by_folder[folder].append(data)
                    file_count += 1
        except Exception as e:
            logger.error(f"Error loading {json_file}: {e}")
            return {}
    
    logger.info(f"✅ Loaded {file_count} file summaries")
    logger.info(f"   Folders identified: {list(files_by_folder.keys())}")
    
    return files_by_folder


def aggregate_folders(aggregator: FolderAggregator, files_by_folder: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Aggregate each folder (bottom-up approach).
    
    Process:
    1. For each folder: aggregate its file summaries
    2. Stop on error (with cache available for retry)
    3. Return list of successful folder summaries
    """
    folder_summaries = []
    
    logger.info("\n" + "="*70)
    logger.info("PHASE 3: FOLDER LEVEL AGGREGATION (Bottom-Up)")
    logger.info("="*70)
    
    for folder_name in sorted(files_by_folder.keys()):
        file_summaries = files_by_folder[folder_name]
        
        logger.info(f"\n[{len(folder_summaries) + 1}/{len(files_by_folder)}]")
        
        # Aggregate this folder
        folder_summary = aggregator.aggregate_folder(folder_name, file_summaries)
        
        if folder_summary is None:
            # Error occurred - stop and report
            logger.error(f"\n❌ STOPPED AT FOLDER: {folder_name}")
            logger.error(f"   Error count so far: {aggregator.folders_errors}")
            logger.error(f"\n💡 TO RETRY:")
            logger.error(f"   - Fix the error and run again")
            logger.error(f"   - Cache is saved, so rerun will skip processed folders")
            logger.error(f"   - Check errors below for details\n")
            
            # Print all errors encountered
            for i, error in enumerate(aggregator.errors, 1):
                logger.error(f"   [{i}] {error}")
            
            return folder_summaries  # Return what we have so far
        
        folder_summaries.append(folder_summary)
    
    return folder_summaries


def aggregate_to_repo_level(aggregator: FolderAggregator, folder_summaries: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Aggregate folder summaries to repo level."""
    if not folder_summaries:
        logger.error("❌ No folder summaries to aggregate to repo level")
        return None
    
    logger.info("\n" + "="*70)
    logger.info("AGGREGATING TO REPOSITORY LEVEL")
    logger.info("="*70)
    
    repo_summary = aggregator.aggregate_to_repo_level(folder_summaries)
    
    if repo_summary is None:
        logger.error("❌ Failed to create repo-level summary")
        logger.error("   Errors encountered:")
        for error in aggregator.errors:
            logger.error(f"   - {error}")
        return None
    
    return repo_summary


def print_final_report(aggregator: FolderAggregator, repo_summary: Optional[Dict[str, Any]]):
    """Print final status report."""
    status = aggregator.get_status_report()
    
    logger.info("\n" + "="*70)
    logger.info("PHASE 3: COMPLETE")
    logger.info("="*70)
    logger.info(f"\n📊 SUMMARY:")
    logger.info(f"   Folders processed: {status['folders_processed']}")
    logger.info(f"   Folders with errors: {status['folders_errors']}")
    logger.info(f"   Repo summary created: {status['repo_summary_complete']}")
    
    if status['total_errors'] > 0:
        logger.info(f"\n⚠️  ERRORS ({status['total_errors']}):")
        for error in status['errors']:
            logger.error(f"   - {error}")
    
    # List output files
    output_dir = Path("storage/metadata/folders")
    if output_dir.exists():
        output_files = list(output_dir.glob("*.json"))
        logger.info(f"\n📁 Output files created:")
        for f in sorted(output_files):
            logger.info(f"   - {f.name}")
    
    # Save report
    report_file = "storage/metadata/phase_3_report.json"
    with open(report_file, 'w') as f:
        json.dump({
            "status": status,
            "timestamp": str(datetime.now()),
            "repo_summary": repo_summary
        }, f, indent=2)
    logger.info(f"\n💾 Report saved: {report_file}")


if __name__ == "__main__":
    try:
        # Initialize aggregator
        aggregator = FolderAggregator(
            llm_client=client,
            storage_dir="storage/metadata/folders"
        )
        
        # Phase 1: Load Phase 2 outputs
        files_by_folder = load_phase_2_files()
        if not files_by_folder:
            logger.error("❌ Could not load Phase 2 outputs")
            exit(1)
        
        # Phase 2: Aggregate folders (bottom-up)
        folder_summaries = aggregate_folders(aggregator, files_by_folder)
        
        if not folder_summaries:
            logger.error("❌ No folders were successfully aggregated")
            exit(1)
        
        logger.info(f"\n✅ Successfully aggregated {len(folder_summaries)} folders")
        
        # Phase 3: Aggregate to repo level
        repo_summary = aggregate_to_repo_level(aggregator, folder_summaries)
        
        # Print final report
        print_final_report(aggregator, repo_summary)
        
        if repo_summary is None:
            exit(1)
        
        logger.info("\n✅ PHASE 3 COMPLETE")
        
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

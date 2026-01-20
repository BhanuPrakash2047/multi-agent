"""
Phase 1 Standalone Runner
Run Neo4j graph builder from command line
"""

import json
import logging
import sys
from pathlib import Path
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from app.storage.neo4j_connector import Neo4jConnector
from app.config import settings


def run_phase_1():
    """Execute Phase 1: Graph Creation."""
    
    logger.info("\n" + "="*70)
    logger.info("PHASE 1: NEO4J GRAPH BUILDER")
    logger.info("="*70)
    
    # Paths - try both possible locations
    scan_results_path = Path(settings.METADATA_STORAGE_PATH) / "scan_results.json"
    
    # Fallback to nested location if not found
    if not scan_results_path.exists():
        scan_results_path = Path(settings.METADATA_STORAGE_PATH) / "scan" / "scan_results.json"
    
    if not scan_results_path.exists():
        logger.error(f"❌ Scan results not found")
        logger.info("Please run Phase 0 first: python -m app.indexing.repo_scanner")
        return False
    
    logger.info(f"✅ Scan results found: {scan_results_path}")
    
    # Load scan results
    with open(scan_results_path, "r") as f:
        scan_results = json.load(f)
    
    logger.info(f"   Files to index: {scan_results['metadata']['total_files']}")
    
    # Try to load Neo4j configuration
    config_file = Path(__file__).parent / ".neo4j_config.json"
    
    if config_file.exists():
        with open(config_file, "r") as f:
            config = json.load(f)
            neo4j_config = config.get("neo4j", {})
            neo4j_uri = neo4j_config.get("uri", "neo4j://localhost:7687")
            neo4j_user = neo4j_config.get("username", "neo4j")
            neo4j_password = neo4j_config.get("password", "password")
            neo4j_db = neo4j_config.get("database", "neo4j")
    else:
        # Default configuration
        neo4j_uri = "neo4j://localhost:7687"
        neo4j_user = "neo4j"
        neo4j_password = "password"  # YOU MUST SET THIS TO YOUR ACTUAL PASSWORD
        neo4j_db = "neo4j"
    
    logger.info(f"\nConnecting to Neo4j...")
    logger.info(f"  URI: {neo4j_uri}")
    logger.info(f"  User: {neo4j_user}")
    
    try:
        connector = Neo4jConnector(
            uri=neo4j_uri,
            username=neo4j_user,
            password=neo4j_password,
            database=neo4j_db
        )
        
        logger.info("✅ Connected to Neo4j successfully!\n")
        
        # Now import and run the builder
        from app.graph.builder import GraphBuilder
        
        logger.info("Building graph...")
        builder = GraphBuilder(connector, str(scan_results_path))
        
        # Build
        builder.create_indexes_and_constraints()
        builder.create_repo_node()
        builder.create_folder_nodes()
        builder.create_file_nodes()
        builder.create_contains_edges()
        validation = builder.validate_graph()
        
        logger.info("\n" + "="*70)
        logger.info("✅ PHASE 1 COMPLETE")
        logger.info("="*70)
        logger.info(f"\n📊 Validation Report:")
        logger.info(json.dumps(validation, indent=2))
        
        connector.close()
        return True
        
    except ConnectionRefusedError as e:
        logger.error("\n" + "!"*70)
        logger.error("❌ CONNECTION FAILED: Cannot connect to Neo4j")
        logger.error("!"*70)
        logger.error("\nPlease ensure:")
        logger.error("  1. Neo4j is RUNNING on localhost:7687")
        logger.error("  2. Neo4j username is 'neo4j'")
        logger.error(f"  3. Your password matches what you set (currently trying: '{neo4j_password}')")
        logger.error("\n🔧 To fix this:")
        logger.error("  A. Update neo4j_password in this script to your actual Neo4j password")
        logger.error("  B. Make sure Neo4j is running:")
        logger.error("     - On Windows: Use Neo4j Desktop or cmd: 'neo4j start'")
        logger.error("     - On Docker: docker run -d -p 7687:7687 neo4j")
        logger.error("     - On Linux: sudo systemctl start neo4j")
        logger.error("\n  C. Verify connection on browser: http://localhost:7474")
        logger.error("\nFull error: " + str(e))
        return False
        
    except Exception as e:
        logger.error("\n" + "!"*70)
        logger.error(f"❌ PHASE 1 FAILED: {e}")
        logger.error("!"*70)
        import traceback
        logger.error(traceback.format_exc())
        return False


if __name__ == "__main__":
    success = run_phase_1()
    sys.exit(0 if success else 1)

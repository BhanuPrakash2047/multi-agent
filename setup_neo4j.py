"""
Setup Phase 1 - Configure Neo4j credentials
"""

import json
from pathlib import Path
import sys
import getpass

def setup_neo4j_credentials():
    """Interactively get Neo4j credentials and save to config."""
    
    print("\n" + "="*70)
    print("NEO4J SETUP CONFIGURATION")
    print("="*70)
    
    print("\nPlease provide your Neo4j credentials:")
    print("(If you just installed Neo4j, default username is 'neo4j')")
    
    uri = input("\nNeo4j URI [neo4j://localhost:7687]: ").strip() or "neo4j://localhost:7687"
    username = input("Username [neo4j]: ").strip() or "neo4j"
    password = getpass.getpass("Password: ")
    database = input("Database [neo4j]: ").strip() or "neo4j"
    
    config = {
        "neo4j": {
            "uri": uri,
            "username": username,
            "password": password,
            "database": database
        }
    }
    
    # Save to .neo4j_config.json
    config_path = Path(__file__).parent / ".neo4j_config.json"
    
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"\n✅ Configuration saved to: {config_path}")
    print("\nYou can now run Phase 1:")
    print("  python run_phase_1.py")
    
    return config


if __name__ == "__main__":
    setup_neo4j_credentials()

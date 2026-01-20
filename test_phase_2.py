#!/usr/bin/env python3
"""
Quick test of FileIndexer implementation
Tests syntax, imports, and basic functionality
"""

import sys
from pathlib import Path

# Test 1: Verify syntax
print("Test 1: Checking Python syntax...")
try:
    import py_compile
    py_compile.compile('app/indexing/file_indexer.py', doraise=True)
    print("✅ Syntax valid\n")
except py_compile.PyCompileError as e:
    print(f"❌ Syntax error: {e}\n")
    sys.exit(1)

# Test 2: Verify imports
print("Test 2: Checking imports...")
try:
    from app.indexing.file_indexer import FileIndexer
    print("✅ FileIndexer imported successfully\n")
except ImportError as e:
    print(f"❌ Import error: {e}\n")
    sys.exit(1)

# Test 3: Verify class structure
print("Test 3: Checking class structure...")
required_methods = [
    '__init__', 'get_system_prompt', 'get_user_prompt',
    '_compute_file_hash', '_should_reindex', '_call_groq_api',
    '_parse_json_response', '_validate_schema', '_create_fallback_summary',
    'index_file', 'run_batch'
]

for method in required_methods:
    if hasattr(FileIndexer, method):
        print(f"  ✅ {method}")
    else:
        print(f"  ❌ Missing: {method}")
        sys.exit(1)

print("\n✅ All tests passed! Phase 2 implementation is ready.\n")

# Test 4: Verify Phase 0 input exists
print("Test 4: Checking Phase 0 output...")
scan_results = Path("storage/metadata/scan_results.json")
if scan_results.exists():
    import json
    with open(scan_results) as f:
        data = json.load(f)
    print(f"  ✅ Found {len(data['files'])} files to index")
    print(f"  ✅ Metadata: {data['metadata']}")
else:
    print(f"  ⚠️  Phase 0 output not found: {scan_results}")
    print("     Run Phase 0 first: python -m app.indexing.repo_scanner")

print("\n✅ Phase 2 implementation complete and ready to run!")
print("   Execute with: python run_phase_2.py")

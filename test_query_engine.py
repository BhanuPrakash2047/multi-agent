"""
Test script for the Repo Query Engine.
Run with: python test_query_engine.py
"""

import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()


def test_query_engine():
    """Test the query engine with various query types."""
    
    print("\n" + "="*70)
    print("🧪 TESTING REPO QUERY ENGINE")
    print("="*70 + "\n")
    
    # Import query engine
    from app.query.engine import QueryEngine
    
    # Initialize engine
    print("📦 Initializing Query Engine...")
    engine = QueryEngine(storage_path="storage")
    print("✅ Engine ready!\n")
    
    # Test queries - covering different query types
    test_queries = [
        # Semantic query
        "How does the orchestrator process queries?",
        
        # Architectural query
        # "What is the overall architecture of this codebase?",
        
        # Locator query
        # "What does the intent_agent do?",
        
        # Dependency query (if Neo4j available)
        # "What files depend on config.py?",
        
        # Cross-cutting
        # "Where is Groq API used in this codebase?",
    ]
    
    for i, query in enumerate(test_queries, 1):
        print("\n" + "="*70)
        print(f"📝 TEST {i}: {query}")
        print("="*70)
        
        result = engine.query(query, verbose=True)
        
        print(f"\n📊 Query Type: {result.get('query_type', 'unknown')}")
        print(f"🎯 Confidence: {result.get('confidence', 0):.0%}")
        print(f"📚 Sources: {result.get('sources', [])}")
        
        print(f"\n💬 ANSWER:")
        print("-"*50)
        print(result.get("answer", "No answer"))
        print("-"*50)
        
        if result.get("debug"):
            debug = result["debug"]
            print(f"\n🔧 Debug Info:")
            print(f"   Strategies: {debug.get('strategies')}")
            print(f"   Vector files: {debug.get('vector_file_count')}")
            print(f"   Keyword matches: {debug.get('keyword_matches')}")
            print(f"   Context length: {debug.get('context_length')} chars")
    
    print("\n" + "="*70)
    print("✅ ALL TESTS COMPLETED")
    print("="*70 + "\n")


def test_repo_agent():
    """Test the repo agent integration."""
    
    print("\n" + "="*70)
    print("🧪 TESTING REPO AGENT")
    print("="*70 + "\n")
    
    from app.agents.repo_agent import RepoAgent
    
    agent = RepoAgent(storage_path="storage")
    
    # Test single query
    query = "How does the file indexing process work?"
    
    print(f"📝 Query: {query}\n")
    
    result = agent.query(query)
    
    print(f"📊 Query Type: {result.get('query_type', 'unknown')}")
    print(f"🎯 Confidence: {result.get('confidence', 0):.0%}")
    print(f"📚 Sources: {result.get('sources', [])}")
    
    print(f"\n💬 ANSWER:")
    print("-"*50)
    print(result.get("answer", "No answer"))
    print("-"*50)


def interactive_mode():
    """Run in interactive mode for testing queries."""
    
    print("\n" + "="*70)
    print("🔮 INTERACTIVE QUERY MODE")
    print("="*70)
    print("Type your questions about the codebase.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    from app.query.engine import QueryEngine
    engine = QueryEngine(storage_path="storage")
    
    while True:
        try:
            query = input("\n❓ Your question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not query:
                continue
            
            result = engine.query(query, verbose=False)
            
            print(f"\n🎯 Confidence: {result.get('confidence', 0):.0%}")
            print(f"\n💬 Answer:\n{result.get('answer', 'No answer')}")
            
            if result.get('sources'):
                print(f"\n📚 Sources: {', '.join(result['sources'])}")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test the Repo Query Engine")
    parser.add_argument("--interactive", "-i", action="store_true", 
                       help="Run in interactive mode")
    parser.add_argument("--agent", "-a", action="store_true",
                       help="Test the RepoAgent integration")
    parser.add_argument("--query", "-q", type=str,
                       help="Run a single query")
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_mode()
    elif args.agent:
        test_repo_agent()
    elif args.query:
        from app.query.engine import QueryEngine
        engine = QueryEngine(storage_path="storage")
        result = engine.query(args.query, verbose=True)
        print(f"\n💬 Answer:\n{result.get('answer', 'No answer')}")
        print(f"\n🎯 Confidence: {result.get('confidence', 0):.0%}")
    else:
        test_query_engine()

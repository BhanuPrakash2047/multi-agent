"""
Neo4j Connection Manager
Handles connection, session management, and utility functions for Neo4j operations.

Author: AI System
Version: 1.0.0
"""

from neo4j import GraphDatabase, Driver, Session
from contextlib import contextmanager
import logging
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)


class Neo4jConnector:
    """
    Manages Neo4j driver and session lifecycle.
    
    Responsibilities:
    - Create and manage driver connection
    - Provide session context managers
    - Execute Cypher queries safely
    - Handle connection errors gracefully
    """
    
    def __init__(
        self,
        uri: str = "neo4j://localhost:7687",
        username: str = "neo4j",
        password: str = "password",
        database: str = "neo4j"
    ):
        """
        Initialize Neo4j connector.
        
        Args:
            uri: Neo4j server URI (default: localhost)
            username: Neo4j username
            password: Neo4j password
            database: Database name
        """
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self.driver: Optional[Driver] = None
        
        self.connect()
    
    def connect(self) -> None:
        """Establish connection to Neo4j."""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password),
                encrypted=False
            )
            
            # Test connection
            with self.driver.session(database=self.database) as session:
                session.run("RETURN 1")
            
            logger.info(f"✅ Connected to Neo4j: {self.uri}")
        
        except Exception as e:
            logger.error(f"❌ Failed to connect to Neo4j: {e}")
            raise
    
    @contextmanager
    def session(self):
        """
        Context manager for Neo4j sessions.
        
        Usage:
            with connector.session() as session:
                result = session.run("MATCH (n) RETURN count(n)")
        """
        session = self.driver.session(database=self.database)
        try:
            yield session
        finally:
            session.close()
    
    def run_query(self, query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict]:
        """
        Execute a Cypher query and return results.
        
        Args:
            query: Cypher query string
            params: Query parameters
            
        Returns:
            List of result records
        """
        params = params or {}
        
        with self.session() as session:
            result = session.run(query, params)
            return [dict(record) for record in result]
    
    def execute_query(self, query: str, params: Optional[Dict[str, Any]] = None) -> int:
        """
        Execute a query that modifies data (CREATE, UPDATE, DELETE).
        
        Args:
            query: Cypher query string
            params: Query parameters
            
        Returns:
            Number of rows affected
        """
        params = params or {}
        
        with self.session() as session:
            result = session.run(query, params)
            summary = result.consume()
            return summary.counters.nodes_created + summary.counters.relationships_created
    
    def clear_database(self) -> None:
        """
        Clear all data from database. USE WITH CAUTION!
        """
        query = "MATCH (n) DETACH DELETE n"
        with self.session() as session:
            session.run(query)
        logger.info("✅ Database cleared")
    
    def close(self) -> None:
        """Close driver connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j driver closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def get_neo4j_connector() -> Neo4jConnector:
    """
    Factory function to get Neo4j connector with default settings.
    
    Returns:
        Neo4jConnector instance
    """
    # Note: 7474 is HTTP port, 7687 is Bolt protocol
    # Update this if your Neo4j uses different port
    return Neo4jConnector(
        uri="neo4j://localhost:7687",
        username="neo4j",
        password="password",  # Change to your actual password
        database="neo4j"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test connection
    try:
        connector = get_neo4j_connector()
        result = connector.run_query("RETURN apoc.version() AS version")
        if result:
            logger.info(f"Neo4j is running: {result}")
        connector.close()
    except Exception as e:
        logger.error(f"Connection test failed: {e}")

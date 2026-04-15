import logging
import os

from dotenv import load_dotenv
from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType  # re-export for convenience

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Neo4j connection parameters
neo4j_uri = os.environ.get("NEO4J_URI")
neo4j_user = os.environ.get("NEO4J_USER")
neo4j_password = os.environ.get("NEO4J_PASSWORD")

if not neo4j_uri or not neo4j_user or not neo4j_password:
    raise ValueError("NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD must be set in .env")

# Shared Graphiti client instance
graphiti_client = Graphiti(neo4j_uri, neo4j_user, neo4j_password)


async def init_graphiti() -> None:
    """
    Must be called once before any add_episode calls.
    Creates Neo4j indexes and constraints required by Graphiti.
    """
    logger.info("Initialising Graphiti indices and constraints…")
    await graphiti_client.build_indices_and_constraints()
    logger.info("Graphiti ready.")

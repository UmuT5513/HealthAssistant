"""
extract_reference.py
====================
Ingests a single FHIR resource into the Graphiti knowledge graph.

Graphiti uses Google Gemini (gemini-2.0-flash) to automatically:
  - Extract named entities from the FHIR JSON
  - Infer semantic relationships between them
  - Store everything as a temporal knowledge graph in Neo4j

There is no need to manually extract references — Graphiti's LLM pipeline
handles entity and relationship discovery from the JSON episode body.
"""

import asyncio
import logging

from utils.graphiti_client import graphiti_client
from utils.fhir_utils import resource_to_episode_args, fhir_to_human_readable

logger = logging.getLogger(__name__)


async def auto_ingest_to_graphiti(resource: dict) -> None:
    """
    Ingest a single FHIR resource dict into Graphiti.

    Graphiti's add_episode sends the JSON to Gemini which extracts entities
    (Patient, Condition, Practitioner…) and relationships (HAS_CONDITION,
    PRESCRIBED_BY, PERFORMED_AT…) automatically, storing them in Neo4j.

    Args:
        resource: Parsed FHIR resource dictionary (from NDJSON line).
    """
    episode_args = resource_to_episode_args(resource)
    summary = fhir_to_human_readable(resource)

    logger.info("Ingesting: %s", summary)
    await graphiti_client.add_episode(**episode_args)
    logger.debug("Done: %s", episode_args["name"])
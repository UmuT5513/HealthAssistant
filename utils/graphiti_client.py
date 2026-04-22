"""
graphiti_client.py
==================
Shared Graphiti singleton.

Provider selection is controlled by two environment variables:

  LLM_PROVIDER        openai (default) | gemini
  EMBEDDING_PROVIDER  openai (default) | huggingface

OpenAI provider uses OPENAI_API_KEY.
Gemini provider uses GEMINI_API_KEY.
HuggingFace embedder runs fully locally — no API key required.
"""

import logging
import os

from dotenv import load_dotenv
from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType  # re-export for convenience

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Neo4j — always required
# ---------------------------------------------------------------------------
neo4j_uri = os.environ.get("NEO4J_URI")
neo4j_user = os.environ.get("NEO4J_USER")
neo4j_password = os.environ.get("NEO4J_PASSWORD")

if not neo4j_uri or not neo4j_user or not neo4j_password:
    raise ValueError("NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD must be set in .env")

# ---------------------------------------------------------------------------
# Provider selection
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai").lower()
EMBEDDING_PROVIDER = os.environ.get("EMBEDDING_PROVIDER", "openai").lower()

VALID_LLM_PROVIDERS = {"openai", "gemini"}
VALID_EMBEDDING_PROVIDERS = {"openai", "huggingface"}

if LLM_PROVIDER not in VALID_LLM_PROVIDERS:
    raise ValueError(
        f"LLM_PROVIDER={LLM_PROVIDER!r} is not supported. "
        f"Choose one of: {sorted(VALID_LLM_PROVIDERS)}"
    )
if EMBEDDING_PROVIDER not in VALID_EMBEDDING_PROVIDERS:
    raise ValueError(
        f"EMBEDDING_PROVIDER={EMBEDDING_PROVIDER!r} is not supported. "
        f"Choose one of: {sorted(VALID_EMBEDDING_PROVIDERS)}"
    )

logger.info("LLM provider      : %s", LLM_PROVIDER)
logger.info("Embedding provider: %s", EMBEDDING_PROVIDER)

# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------
from graphiti_core.llm_client.config import LLMConfig  # noqa: E402

if LLM_PROVIDER == "openai":
    from graphiti_core.llm_client.openai_client import OpenAIClient

    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY must be set in .env when LLM_PROVIDER=openai")

    # gpt-4o-mini is the default Graphiti model — fast and cost-effective.
    # Switch to gpt-4o for higher quality at greater cost.
    _llm_client = OpenAIClient(
        config=LLMConfig(
            api_key=openai_api_key,
            model="gpt-4o-mini",
            small_model="gpt-4o-mini",
        )
    )

elif LLM_PROVIDER == "gemini":
    from graphiti_core.llm_client.gemini_client import GeminiClient

    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY must be set in .env when LLM_PROVIDER=gemini")

    # gemini-2.5-flash: fast and cost-effective.
    # Switch to gemini-2.5-pro for higher quality.
    _llm_client = GeminiClient(
        config=LLMConfig(
            api_key=gemini_api_key,
            model="gemini-2.5-flash",
            small_model="gemini-2.5-flash-lite",
        )
    )

# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------
if EMBEDDING_PROVIDER == "openai":
    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig

    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY must be set in .env when EMBEDDING_PROVIDER=openai"
        )

    # text-embedding-3-small: 1536-dim, very cost-effective, strong quality.
    # Switch to text-embedding-3-large for best quality.
    _embedder = OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key=openai_api_key,
            embedding_model="text-embedding-3-small",
        )
    )

elif EMBEDDING_PROVIDER == "huggingface":
    from utils.hf_embedder import HuggingFaceEmbedder, HuggingFaceEmbedderConfig

    # Runs 100 % locally — no API key needed. CUDA recommended for speed.
    _embedder = HuggingFaceEmbedder(
        HuggingFaceEmbedderConfig(
            model_name="neuml/pubmedbert-base-embeddings",
            device=os.environ.get("HF_DEVICE", "cuda"),
        )
    )

# ---------------------------------------------------------------------------
# Shared Graphiti client instance
# ---------------------------------------------------------------------------
graphiti_client = Graphiti(
    neo4j_uri,
    neo4j_user,
    neo4j_password,
    llm_client=_llm_client,
    embedder=_embedder,
)


async def init_graphiti() -> None:
    """
    Must be called once before any add_episode calls.
    Creates Neo4j indexes and constraints required by Graphiti.
    """
    logger.info("Initialising Graphiti indices and constraints…")
    await graphiti_client.build_indices_and_constraints()
    logger.info("Graphiti ready.")

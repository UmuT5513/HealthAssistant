"""
hf_embedder.py
==============
A Graphiti-compatible embedder that runs a local HuggingFace
sentence-transformers model — completely free, no API calls.

Default model: BAAI/bge-small-en-v1.5  (384-dim, fast, high quality)
Other good free choices:
  - all-MiniLM-L6-v2           (384-dim, very fast)
  - BAAI/bge-base-en-v1.5      (768-dim, better quality, slower)
  - thenlper/gte-small          (384-dim, strong on long texts)
"""

import asyncio
import logging
from typing import Any

from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class HuggingFaceEmbedderConfig(EmbedderConfig):
    """Configuration for the local HuggingFace embedder."""
    model_name: str = "BAAI/bge-small-en-v1.5"
    device: str = "cpu"          
    normalize_embeddings: bool = True


class HuggingFaceEmbedder(EmbedderClient):
    """
    Graphiti EmbedderClient that wraps a sentence-transformers model.

    The model is downloaded on first use (~90 MB for bge-small)
    and cached locally by HuggingFace in ~/.cache/huggingface/.
    """

    def __init__(self, config: HuggingFaceEmbedderConfig | None = None):
        self.config = config or HuggingFaceEmbedderConfig()
        logger.info(
            "Loading HuggingFace embedding model '%s' on device '%s'…",
            self.config.model_name,
            self.config.device,
        )
        self._model = SentenceTransformer(
            self.config.model_name,
            device=self.config.device,
        )
        logger.info("Embedding model loaded.")

    def _encode(self, texts: list[str]) -> list[list[float]]:
        """Synchronous encoding — runs in a thread pool via create/create_batch."""
        vectors = self._model.encode(
            texts,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]

    async def create(self, input_data: str | list | Any) -> list[float]:
        """Embed a single string. Required by EmbedderClient."""
        text = input_data if isinstance(input_data, str) else str(input_data)
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(None, self._encode, [text])
        return results[0]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        """Embed a list of strings in one efficient batch call."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._encode, input_data_list)

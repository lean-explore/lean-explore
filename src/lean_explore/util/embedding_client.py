"""Embedding generation client using sentence transformers."""

import asyncio
import gc
import logging
import os
from typing import Any

import numpy as np
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from lean_explore.util.device import select_device
from lean_explore.util.query_batcher import MAX_QUERY_BATCH, QueryBatcher

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 8


class EmbeddingResponse(BaseModel):
    """Response from embedding generation."""

    texts: list[str]
    """Original input texts."""

    embeddings: list[list[float]]
    """List of embeddings (one per input text)."""

    model: str
    """Model name used for generation."""


class EmbeddingClient:
    """Client for generating text embeddings."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
        half_precision: bool = False,
    ):
        """Initialize the embedding client.

        Args:
            model_name: Name of the sentence transformer model
            device: Device to use ("cuda", "mps", "cpu"). Auto-detects if None.
            max_length: Maximum sequence length for tokenization. If None, uses
                model default. Lower values reduce memory usage.
            batch_size: Batch size for encode calls. Falls back to the
                LEAN_EXPLORE_EMBEDDING_BATCH_SIZE env var, then to
                DEFAULT_BATCH_SIZE. Raise on large-VRAM hardware for better
                throughput.
            half_precision: Load the model in float16 on a GPU, halving its
                memory. Ignored on other devices.
        """
        self.model_name = model_name
        self.device = device or self._select_device()
        self.max_length = max_length
        chosen = batch_size or int(os.getenv("LEAN_EXPLORE_EMBEDDING_BATCH_SIZE") or 0)
        if chosen < 0:
            raise ValueError("the embedding batch size must be positive")
        self.batch_size = chosen or DEFAULT_BATCH_SIZE
        logger.info("Loading embedding model %s on %s", model_name, self.device)
        model_kwargs: dict[str, Any] = {}
        if half_precision and self.device.startswith("cuda"):
            import torch

            model_kwargs["torch_dtype"] = torch.float16
        options: dict[str, Any] = {"model_kwargs": model_kwargs} if model_kwargs else {}
        self.model: Any = SentenceTransformer(model_name, device=self.device, **options)

        # Set max sequence length if specified
        if max_length is not None:
            self.model.max_seq_length = max_length
            logger.info("Set max sequence length to %d", max_length)

        # Queries are short, so more of them fit than of the documents that the
        # default is for. A size that was chosen, for lack of memory, is kept to.
        self._model_thread = QueryBatcher(
            self._encode_queries, min(chosen or MAX_QUERY_BATCH, MAX_QUERY_BATCH)
        )

    def stop(self) -> None:
        """Take no more work and cancel queries that wait, without waiting."""
        self._model_thread.stop()

    def close(self) -> None:
        """Cancel queries that wait, and wait for the model to finish (blocking).

        Nothing can be embedded afterwards, and the model's memory is given back.
        """
        self._model_thread.close()
        self.model = None
        gc.collect()  # Models of the library refer to themselves.
        if self.device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()

    def _select_device(self) -> str:
        """Select best available device (CUDA, then MPS, then CPU)."""
        return select_device(allow_mps=True)

    def _encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        """Run the model on texts and wait for the result (blocking)."""
        return self._model_thread.run(
            self._run_model, texts, is_query, self.batch_size
        ).result()

    def _encode_queries(self, texts: list[str]) -> np.ndarray:
        """Run the model on queries of several searches, as one batch."""
        return self._run_model(texts, True, max(self.batch_size, len(texts)))

    def _run_model(
        self, texts: list[str], is_query: bool, batch_size: int
    ) -> np.ndarray:
        """Run the model on texts, in the thread that uses it."""
        # Use query prompt for search queries, no prompt for documents
        encode_kwargs: dict[str, Any] = {
            "show_progress_bar": False,
            "convert_to_numpy": True,
            "batch_size": batch_size,
        }
        if is_query and self._has_query_prompt():
            encode_kwargs["prompt_name"] = "query"
        return np.asarray(self.model.encode(texts, **encode_kwargs))

    def _has_query_prompt(self) -> bool:
        """Whether queries are encoded with the model's ``query`` prompt.

        Asymmetric models such as Qwen3-Embedding define one. A model that
        defines prompts but none for queries encodes queries as it does
        documents, rather than failing on a prompt it does not have.
        """
        prompts = getattr(self.model, "prompts", None)
        return not isinstance(prompts, dict) or "query" in prompts

    async def embedding_dimension(self) -> int:
        """Return the number of values in each embedding."""
        dimension = self.model.get_sentence_embedding_dimension()
        if dimension is None:  # Not every model declares it.
            dimension = (await self.embed_array(["size"])).shape[1]
        return int(dimension)

    async def embed_array(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Generate embeddings as one float32 array, one row per text.

        Unlike ``embed``, the embeddings are not turned into lists of floats,
        which is costly for many texts.

        Args:
            texts: List of text strings to embed
            is_query: If True, encode as search queries (see ``embed``).

        Returns:
            Array of shape (len(texts), dimension) and dtype float32.
        """
        if not texts:
            return np.empty((0, await self.embedding_dimension()), dtype=np.float32)
        return np.asarray(await self._run(texts, is_query), dtype=np.float32)

    async def _run(self, texts: list[str], is_query: bool) -> np.ndarray:
        """Run the model in its thread, keeping the event loop free.

        Single queries that wait for the model are embedded together.
        """
        if is_query and len(texts) == 1:
            query = self._model_thread.submit(texts[0])
            return (await asyncio.wrap_future(query))[np.newaxis]
        return await asyncio.wrap_future(
            self._model_thread.run(self._run_model, texts, is_query, self.batch_size)
        )

    async def embed(
        self, texts: list[str], is_query: bool = False
    ) -> EmbeddingResponse:
        """Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed
            is_query: If True, encode as search queries using the model's query
                prompt. If False (default), encode as documents without prompt.
                Qwen3-Embedding models are asymmetric and perform better when
                queries use prompt_name="query".

        Returns:
            EmbeddingResponse with texts, embeddings, and model info
        """
        vectors = await self._run(texts, is_query)
        return EmbeddingResponse(
            texts=texts,
            embeddings=vectors.tolist(),
            model=self.model_name,
        )

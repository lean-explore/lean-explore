"""Remote embedding client that delegates to a running backend server."""

import asyncio
import logging

import numpy as np
import requests

from lean_explore.util.embedding_client import EmbeddingResponse

logger = logging.getLogger(__name__)


class RemoteEmbeddingClient:
    """Client that generates embeddings via a remote backend endpoint.

    Provides the same interface as EmbeddingClient but avoids loading the
    model locally, instead delegating to an already-running server that has
    the model loaded on GPU.
    """

    def __init__(self, server_url: str, timeout: int = 120):
        """Initialize the remote embedding client.

        Args:
            server_url: Base URL of the backend server (e.g. http://localhost:5001).
            timeout: Request timeout in seconds.
        """
        self.server_url = server_url.rstrip("/")
        self.endpoint = f"{self.server_url}/api/v2/embed"
        self.timeout = timeout
        self.model_name = "remote"
        self._dimension: int | None = None
        logger.info("Using remote embedding server at %s", self.endpoint)

    def close(self) -> None:
        """Do nothing, as nothing is held (see ``EmbeddingClient.close``)."""

    async def embed(
        self, texts: list[str], is_query: bool = False
    ) -> EmbeddingResponse:
        """Generate embeddings by calling the remote server.

        Args:
            texts: List of text strings to embed.
            is_query: Ignored for remote client (server handles encoding).

        Returns:
            EmbeddingResponse with texts, embeddings, and model info.
        """
        loop = asyncio.get_running_loop()
        # The request blocks, so it runs in a worker thread: the event loop can
        # meanwhile write the previous batch.
        response = await loop.run_in_executor(None, self._post, texts)
        response.raise_for_status()
        data = response.json()

        return EmbeddingResponse(
            texts=texts,
            embeddings=data["embeddings"],
            model=data.get("model", "remote"),
        )

    async def embed_array(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Generate embeddings as one float32 array, one row per text.

        Args:
            texts: List of text strings to embed.
            is_query: Ignored for remote client (server handles encoding).

        Returns:
            Array of shape (len(texts), dimension) and dtype float32.
        """
        if not texts:
            return np.empty((0, await self.embedding_dimension()), dtype=np.float32)
        response = await self.embed(texts, is_query=is_query)
        return np.asarray(response.embeddings, dtype=np.float32)

    async def embedding_dimension(self) -> int:
        """Return the number of values in each embedding.

        The server is asked once, by embedding one short text.
        """
        if self._dimension is None:
            vectors = await self.embed_array(["size"])
            if vectors.ndim != 2 or vectors.shape[0] != 1:
                raise ValueError(f"Expected one embedding, got shape {vectors.shape}")
            self._dimension = int(vectors.shape[1])
        return self._dimension

    def _post(self, texts: list[str]) -> requests.Response:
        """Send texts to the server's embedding endpoint."""
        return requests.post(
            self.endpoint,
            json={"texts": texts},
            timeout=self.timeout,
        )

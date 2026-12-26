"""The stored embeddings on a GPU, to shortlist an exact search.

The tree styles compare the query with every stored embedding. FAISS does so on
one CPU core, reading several gigabytes, which takes a few tenths of a second.
On a GPU it is a matrix product of milliseconds, but rounded differently.
So the GPU only names the vectors that can be among the nearest, a few more
than are wanted, and FAISS scores and orders those: the results are the ones
FAISS finds by itself (see SearchIndexes).

``LEAN_EXPLORE_GPU_SEARCH`` chooses: unset or ``auto`` uses a CUDA device that
has the memory free, ``0`` never does, and ``1`` warns when it cannot.
"""

import logging
import os
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

GPU_SEARCH_VARIABLE = "LEAN_EXPLORE_GPU_SEARCH"
GPU_MEMORY_MARGIN = 2 * 2**30
"""Free GPU memory, in bytes, that must be left once the vectors are loaded."""
NORM_TOLERANCE = 0.01
"""How far from 1 the length of a stored vector may be. The shortlist allows for
the rounding of normalized vectors; that of longer ones can be anything."""
_BLOCK_ROWS = 65536
"""Vectors copied to the device at a time."""
_OFF = {"0", "false", "no", "off"}


class GpuVectors:
    """Vectors on a torch device, searched exactly by inner product."""

    def __init__(
        self,
        read: Callable[[int, int], np.ndarray],
        count: int,
        dimension: int,
        device: str,
    ):
        """Copy the vectors to the device.

        Args:
            read: Returns a block of vectors, given its first row and length.
            count: Number of vectors.
            dimension: Values in each vector.
            device: A torch device name.

        Raises:
            ValueError: If a vector is not normalized.
        """
        import torch

        self._torch: Any = torch
        self._device = device
        self._in_use = threading.Lock()
        """Held by the search that uses the matrix: the device does one at a
        time anyway, and the memory is free once release() returns."""
        self._matrix: Any = torch.empty(
            (count, dimension), dtype=torch.float32, device=device
        )
        for start in range(0, count, _BLOCK_ROWS):
            length = min(_BLOCK_ROWS, count - start)
            rows = torch.from_numpy(np.ascontiguousarray(read(start, length)))
            block = rows.to(device)
            if not bool(((block.norm(dim=1) - 1).abs() < NORM_TOLERANCE).all()):
                raise ValueError("the stored vectors are not normalized")
            self._matrix[start : start + length] = block

    def __len__(self) -> int:
        """Number of vectors."""
        return int(self._matrix.shape[0])

    def release(self) -> None:
        """Free the device's memory, after a running search. Later ones fail."""
        with self._in_use:
            self._matrix = None
        if self._device.startswith("cuda"):
            self._torch.cuda.empty_cache()

    def nearest(self, query: np.ndarray, count: int) -> tuple[np.ndarray, float]:
        """The rows of the vectors nearest the query.

        Args:
            query: The query vector (float32).
            count: Number of rows to return, at most the number of vectors.

        Returns:
            The rows (int64), and the lowest score among them: no other
            vector scores higher, up to rounding.

        Raises:
            RuntimeError: If the vectors were released.
        """
        with self._in_use, self._torch.inference_mode():
            if self._matrix is None:
                raise RuntimeError("the vectors were released")
            vector = self._torch.from_numpy(query).to(self._device)
            scores, rows = self._torch.topk(self._matrix @ vector, count)
            return rows.cpu().numpy(), float(scores[-1])


def _device_with(needed_bytes: int) -> str | None:
    """The device that can hold this many bytes, or None to use the CPU."""
    setting = (os.getenv(GPU_SEARCH_VARIABLE) or "auto").strip().lower()
    if setting in _OFF:
        return None
    explain = logger.info if setting in ("", "auto") else logger.warning
    import torch

    if not torch.cuda.is_available():
        explain("Exact search runs on the CPU: there is no CUDA device")
        return None
    free, _ = torch.cuda.mem_get_info()
    if free < needed_bytes + GPU_MEMORY_MARGIN:
        logger.warning(
            "Exact search runs on the CPU: the embeddings take %.1f GB and the "
            "GPU has %.1f GB free",
            needed_bytes / 2**30,
            free / 2**30,
        )
        return None
    return "cuda"


def load_gpu_vectors(index: Any) -> GpuVectors | None:
    """Copy a FAISS index's vectors to a GPU, if the setting and memory allow.

    Args:
        index: A FAISS index that can reconstruct its vectors by position.

    Returns:
        The vectors, or None when searches are to stay on the CPU.
    """
    import faiss

    exact_types = (faiss.IndexFlat, faiss.IndexIVFFlat)
    if (
        not isinstance(index, exact_types)
        or index.metric_type != faiss.METRIC_INNER_PRODUCT
        or index.ntotal == 0
        or getattr(index, "parallel_mode", 0) != 0  # Orders equal scores its own way.
    ):
        return None
    try:
        device = _device_with(index.ntotal * index.d * 4)
        if device is None:
            return None
        vectors = GpuVectors(index.reconstruct_n, index.ntotal, index.d, device)
    except Exception as error:  # No torch, or a device that fails.
        logger.warning("Exact search runs on the CPU: %r", error)
        return None
    logger.info("Holding %d embeddings on the GPU for exact search", len(vectors))
    return vectors

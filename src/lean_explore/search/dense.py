"""Exact dense search over a matrix held on a GPU.

The tree styles search every stored embedding for each query, and read the
stored vectors of a few thousand candidates. On a CPU the first is a scan of
the whole FAISS index and the second a read from disk; with the vectors on a
GPU both are one small matrix product. The results are the CPU's up to
floating-point rounding (see docs/search-styles.md).

``LEAN_EXPLORE_GPU_SEARCH`` chooses: unset or ``auto`` uses a CUDA device
when there is one with enough free memory, ``0`` never does, and ``1`` asks
for it and warns when it cannot be had. Without it the CPU path is used.
"""

import logging
import os
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

GPU_SEARCH_VARIABLE = "LEAN_EXPLORE_GPU_SEARCH"
GPU_MEMORY_MARGIN = 2 * 2**30
"""Free GPU memory, in bytes, left over after a matrix is loaded."""
_COPY_ROWS = 65536
"""Rows moved to the device, or scored in half precision, at a time."""
_OFF = {"0", "false", "no", "off"}


def gpu_search_setting() -> str:
    """LEAN_EXPLORE_GPU_SEARCH as ``"auto"``, ``"on"`` or ``"off"``."""
    value = (os.getenv(GPU_SEARCH_VARIABLE) or "auto").strip().lower()
    if value in ("", "auto"):
        return "auto"
    return "off" if value in _OFF else "on"


def gpu_search_device(needed_bytes: int, what: str) -> str | None:
    """The device to hold ``needed_bytes`` of vectors on, or None for the CPU.

    Args:
        needed_bytes: Size of the vectors.
        what: What the vectors are, for the log.
    """
    setting = gpu_search_setting()
    if setting == "off":
        return None
    warn = logger.warning if setting == "on" else logger.info
    try:
        import torch

        if not torch.cuda.is_available():
            warn("No CUDA device: %s stays on the CPU", what)
            return None
        free, _ = torch.cuda.mem_get_info()
    except Exception as error:  # No torch, or a device that cannot be asked.
        warn("%s stays on the CPU: %s", what, type(error).__name__)
        return None
    if free < needed_bytes + GPU_MEMORY_MARGIN:
        logger.warning(
            "%s stays on the CPU: it needs %.1f GB of GPU memory and %.1f GB is free",
            what,
            needed_bytes / 2**30,
            free / 2**30,
        )
        return None
    return "cuda"


class DeviceMatrix:
    """Row vectors on a torch device, searched exactly by inner product."""

    def __init__(self, rows: np.ndarray, device: str):
        """Copy the rows to the device, in their own precision.

        Args:
            rows: A float32 or float16 array with one vector per row; it may
                be memory-mapped, and is read a block at a time.
            device: A torch device name.
        """
        import torch

        self._torch: Any = torch
        self.device = device
        matrix = torch.empty(rows.shape, dtype=_torch_type(torch, rows), device=device)
        for start in range(0, len(rows), _COPY_ROWS):
            block = np.array(rows[start : start + _COPY_ROWS])
            matrix[start : start + len(block)] = torch.from_numpy(block).to(device)
        self.matrix: torch.Tensor = matrix

    def __len__(self) -> int:
        """Number of rows."""
        return int(self.matrix.shape[0])

    def _query(self, query: np.ndarray) -> "torch.Tensor":
        """The query on the device, in single precision."""
        vector = np.ascontiguousarray(query, dtype=np.float32)
        return self._torch.from_numpy(vector).to(self.device)

    def _scores(self, query: np.ndarray) -> "torch.Tensor":
        """Every row's inner product with the query, in single precision."""
        torch, vector = self._torch, self._query(query)
        if self.matrix.dtype == torch.float32:
            return self.matrix @ vector
        scores = torch.empty(len(self), dtype=torch.float32, device=self.device)
        for start in range(0, len(self), _COPY_ROWS):
            block = self.matrix[start : start + _COPY_ROWS].float()
            scores[start : start + len(block)] = block @ vector
        return scores

    def nearest(self, query: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        """The rows with the largest inner product with the query.

        Args:
            query: The query vector.
            count: The most rows to return.

        Returns:
            Scores (float32) and row numbers (int64), best first.
        """
        count = min(count, len(self))
        if count <= 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
        with self._torch.inference_mode():
            scores, rows = self._torch.topk(self._scores(query), count)
            return scores.cpu().numpy(), rows.cpu().numpy().astype(np.int64)

    def similarities(self, rows: np.ndarray, query: np.ndarray) -> np.ndarray:
        """The inner product of the query with each of these rows.

        Args:
            rows: Row numbers.
            query: The query vector.

        Returns:
            A float32 array with one value per row number.
        """
        if len(rows) == 0:
            return np.zeros(0, dtype=np.float32)
        torch = self._torch
        with torch.inference_mode():
            index = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.int64))
            chosen = self.matrix[index.to(self.device)].float()
            return (chosen @ self._query(query)).cpu().numpy()


def _torch_type(torch: Any, rows: np.ndarray) -> Any:
    """The torch type of a float32 or float16 array."""
    if rows.dtype == np.float32:
        return torch.float32
    if rows.dtype == np.float16:
        return torch.float16
    raise ValueError(f"vectors must be float32 or float16, not {rows.dtype}")


def load_on_gpu(rows_of: Any, needed_bytes: int, what: str) -> DeviceMatrix | None:
    """Put vectors on a GPU if the setting and its memory allow.

    Args:
        rows_of: Called without arguments for the array of vectors, only
            once a device has been chosen.
        needed_bytes: Size of the vectors.
        what: What the vectors are, for the log.

    Returns:
        The matrix on the device, or None when the CPU path is to be used.
    """
    device = gpu_search_device(needed_bytes, what)
    if device is None:
        return None
    try:
        matrix = DeviceMatrix(rows_of(), device)
    except Exception as error:  # Out of memory, or a device that fails.
        logger.warning("%s stays on the CPU: %s", what, type(error).__name__)
        return None
    logger.info("%s on %s (%.1f GB)", what, device, needed_bytes / 2**30)
    return matrix

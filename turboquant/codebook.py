"""
Codebook management: pre-compute, cache, and load Lloyd-Max codebooks.
"""

import os
import torch
import numpy as np

from turboquant.lloyd_max import compute_lloyd_max_codebook


_CODEBOOK_DIR = os.path.join(os.path.dirname(__file__), "..", "codebooks")


class Codebook:
    """A pre-computed Lloyd-Max codebook for a given (d, b) pair."""

    def __init__(self, centroids: torch.Tensor, boundaries: torch.Tensor):
        self.centroids = centroids    # (2^b,)
        self.boundaries = boundaries  # (2^b + 1,) — boundaries[0]=-1, boundaries[-1]=1

    @property
    def n_levels(self) -> int:
        return self.centroids.shape[0]

    @property
    def n_bits(self) -> int:
        return int(np.log2(self.n_levels))

    def to(self, device: torch.device | str) -> "Codebook":
        return Codebook(
            self.centroids.to(device),
            self.boundaries.to(device),
        )


class CodebookManager:
    """Manage pre-computed codebooks with disk caching."""

    def __init__(self, cache_dir: str | None = None):
        self.cache_dir = cache_dir or _CODEBOOK_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        self._cache: dict[tuple[int, int], Codebook] = {}

    def _cache_path(self, d: int, b: int) -> str:
        return os.path.join(self.cache_dir, f"codebook_d{d}_b{b}.pt")

    def get(self, d: int, b: int, device: torch.device | str = "cpu") -> Codebook:
        """Get a codebook for dimension d and bit-width b. Compute if not cached."""
        key = (d, b)
        if key in self._cache:
            return self._cache[key].to(device)

        path = self._cache_path(d, b)
        if os.path.exists(path):
            data = torch.load(path, weights_only=True)
            codebook = Codebook(data["centroids"], data["boundaries"])
        else:
            centroids_np, boundaries_np = compute_lloyd_max_codebook(d, b)
            centroids = torch.from_numpy(centroids_np).float()
            boundaries = torch.from_numpy(boundaries_np).float()
            codebook = Codebook(centroids, boundaries)
            torch.save(
                {"centroids": centroids, "boundaries": boundaries},
                path,
            )

        self._cache[key] = codebook
        return codebook.to(device)

    def precompute(self, dims: list[int], bits: list[int]) -> None:
        """Pre-compute codebooks for all (d, b) combinations."""
        for d in dims:
            for b in bits:
                self.get(d, b)


# Global singleton
_manager = CodebookManager()


def get_codebook(d: int, b: int, device: torch.device | str = "cpu") -> Codebook:
    """Convenience function to get a codebook from the global manager."""
    return _manager.get(d, b, device)

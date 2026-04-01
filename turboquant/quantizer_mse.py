"""
TurboQuant_MSE: Algorithm 1 from the paper.

MSE-optimal vector quantization via random rotation + per-coordinate scalar quantization.

Procedure:
1. Record vector norm
2. Normalize to unit sphere
3. Apply random rotation (Haar)
4. Quantize each coordinate independently using Lloyd-Max optimal codebook
5. Dequantize: centroid lookup -> inverse rotation -> rescale by norm
"""

import torch
from dataclasses import dataclass

from turboquant.codebook import Codebook, get_codebook
from turboquant.rotation import generate_rotation_matrix


@dataclass
class QuantizedTensor:
    """Storage for a quantized tensor."""
    indices: torch.Tensor   # (*, d) uint8 indices into codebook
    norms: torch.Tensor     # (*, 1) per-vector norms in float16
    n_bits: int
    head_dim: int


class TurboQuantMSE:
    """TurboQuant_MSE quantizer (Algorithm 1).

    Args:
        head_dim: Dimension of each head (d).
        n_bits: Number of bits per coordinate.
        layer_idx: Layer index (used as seed for rotation matrix).
        device: Target device.
    """

    def __init__(
        self,
        head_dim: int,
        n_bits: int,
        layer_idx: int = 0,
        device: torch.device | str = "cpu",
    ):
        self.head_dim = head_dim
        self.n_bits = n_bits
        self.device = device

        # Pre-compute rotation matrix (deterministic per layer)
        self.rotation = generate_rotation_matrix(head_dim, seed=layer_idx * 1000).to(device)

        # Pre-compute codebook
        self.codebook = get_codebook(head_dim, n_bits, device)

    def quantize(self, x: torch.Tensor) -> QuantizedTensor:
        """Quantize input tensor.

        Args:
            x: Input tensor of shape (*, d) where d = head_dim.

        Returns:
            QuantizedTensor with indices and norms.
        """
        original_shape = x.shape
        d = self.head_dim
        assert x.shape[-1] == d

        # Flatten leading dims
        x_flat = x.reshape(-1, d).float()

        # Step 1: Record norms
        norms = x_flat.norm(dim=-1, keepdim=True)  # (N, 1)

        # Step 2: Normalize (handle zero vectors)
        safe_norms = norms.clamp(min=1e-8)
        x_unit = x_flat / safe_norms  # (N, d)

        # Step 3: Rotate (ensure device match)
        device = x_flat.device
        rotation = self.rotation.to(device)
        y = x_unit @ rotation.T  # (N, d)

        # Step 4: Quantize each coordinate using boundaries
        inner_bounds = self.codebook.boundaries[1:-1].to(device)  # (2^b - 1,)
        indices = torch.bucketize(y, inner_bounds)  # (N, d), values in [0, 2^b - 1]
        indices = indices.clamp(0, self.codebook.n_levels - 1)

        return QuantizedTensor(
            indices=indices.to(torch.uint8),
            norms=norms.to(torch.float16).reshape(*original_shape[:-1], 1),
            n_bits=self.n_bits,
            head_dim=d,
        )

    def dequantize(self, qt: QuantizedTensor) -> torch.Tensor:
        """Dequantize back to full-precision tensor.

        Args:
            qt: QuantizedTensor from quantize().

        Returns:
            Reconstructed tensor with the same shape as the original input.
        """
        norms_shape = qt.norms.shape
        output_shape = (*norms_shape[:-1], self.head_dim)

        device = qt.norms.device
        indices_flat = qt.indices.reshape(-1, self.head_dim).long().to(device)
        indices_flat = indices_flat.clamp(0, self.codebook.n_levels - 1)
        norms_flat = qt.norms.reshape(-1, 1).float()

        # Step 5a: Centroid lookup
        centroids = self.codebook.centroids.to(device)
        y_hat = centroids[indices_flat]  # (N, d)

        # Step 5b: Inverse rotation
        rotation = self.rotation.to(device)
        x_hat = y_hat @ rotation  # (N, d)

        # Step 5c: Rescale
        x_hat = x_hat * norms_flat

        return x_hat.reshape(output_shape)

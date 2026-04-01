"""
TurboQuant_prod: Algorithm 2 from the paper.

Two-stage quantizer for unbiased inner product preservation:
    Stage 1: TurboQuant_MSE with (b-1) bits
    Stage 2: QJL (Quantized Johnson-Lindenstrauss) on residual with 1 bit

Guarantees:
    E[<y, x̃>] = <y, x>  (unbiased)
    D_prod <= (sqrt(3) * pi^2 * ||y||^2 / d) * (1/4^b)
"""

import torch
import math
from dataclasses import dataclass

from turboquant.quantizer_mse import TurboQuantMSE, QuantizedTensor


@dataclass
class QuantizedTensorProd:
    """Storage for a two-stage quantized tensor."""
    mse_quantized: QuantizedTensor  # Stage 1: MSE quantized data
    qjl_signs: torch.Tensor         # (*, d) sign bits as int8 (+1/-1)
    residual_norms: torch.Tensor    # (*, 1) ||r||_2 in float16
    total_bits: int
    head_dim: int


class TurboQuantProd:
    """TurboQuant_prod quantizer (Algorithm 2).

    Args:
        head_dim: Dimension of each head (d).
        n_bits: Total bits per coordinate (MSE uses b-1, QJL uses 1).
        layer_idx: Layer index (used as seed).
        device: Target device.
    """

    def __init__(
        self,
        head_dim: int,
        n_bits: int,
        layer_idx: int = 0,
        device: torch.device | str = "cpu",
    ):
        assert n_bits >= 2, "TurboQuant_prod requires at least 2 bits (1 for MSE + 1 for QJL)"
        self.head_dim = head_dim
        self.n_bits = n_bits
        self.device = device

        # Stage 1: MSE quantizer with (b-1) bits
        self.mse_quantizer = TurboQuantMSE(
            head_dim=head_dim,
            n_bits=n_bits - 1,
            layer_idx=layer_idx,
            device=device,
        )

        # Stage 2: QJL random matrix S ~ N(0, 1) of shape (d, d)
        gen = torch.Generator(device="cpu").manual_seed(layer_idx * 1000 + 7)
        self.S = torch.randn(head_dim, head_dim, generator=gen, dtype=torch.float32).to(device)

    def quantize(self, x: torch.Tensor) -> QuantizedTensorProd:
        """Two-stage quantization.

        Args:
            x: Input tensor of shape (*, d).

        Returns:
            QuantizedTensorProd with MSE indices, QJL signs, and norms.
        """
        d = self.head_dim
        original_shape = x.shape
        assert x.shape[-1] == d

        # Stage 1: MSE quantization with (b-1) bits
        mse_qt = self.mse_quantizer.quantize(x)
        x_mse_hat = self.mse_quantizer.dequantize(mse_qt)

        # Compute residual
        x_flat = x.reshape(-1, d).float()
        x_mse_flat = x_mse_hat.reshape(-1, d).float()
        residual = x_flat - x_mse_flat  # (N, d)

        # Record residual norms
        residual_norms = residual.norm(dim=-1, keepdim=True)  # (N, 1)

        # Stage 2: QJL — sign(S @ r)
        qjl_proj = residual @ self.S.T  # (N, d)
        qjl_signs = torch.sign(qjl_proj)  # (N, d), values in {-1, 0, 1}
        qjl_signs[qjl_signs == 0] = 1.0  # Resolve ties

        return QuantizedTensorProd(
            mse_quantized=mse_qt,
            qjl_signs=qjl_signs.to(torch.int8).reshape(*original_shape[:-1], d),
            residual_norms=residual_norms.to(torch.float16).reshape(*original_shape[:-1], 1),
            total_bits=self.n_bits,
            head_dim=d,
        )

    def dequantize(self, qt: QuantizedTensorProd) -> torch.Tensor:
        """Two-stage dequantization.

        x̃ = x̃_mse + (sqrt(pi/2) / d) * gamma * S^T @ qjl_signs

        Args:
            qt: QuantizedTensorProd from quantize().

        Returns:
            Reconstructed tensor.
        """
        d = self.head_dim
        norms_shape = qt.residual_norms.shape
        output_shape = (*norms_shape[:-1], d)

        # Stage 1: Dequantize MSE part
        x_mse_hat = self.mse_quantizer.dequantize(qt.mse_quantized)

        # Stage 2: QJL correction
        signs_flat = qt.qjl_signs.reshape(-1, d).float()
        gamma_flat = qt.residual_norms.reshape(-1, 1).float()

        # Dequantize QJL: (sqrt(pi/2) / d) * gamma * S^T @ z
        qjl_correction = (math.sqrt(math.pi / 2) / d) * gamma_flat * (signs_flat @ self.S)

        x_hat = x_mse_hat.reshape(-1, d).float() + qjl_correction
        return x_hat.reshape(output_shape)

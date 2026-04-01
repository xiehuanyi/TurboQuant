"""Tests for TurboQuant_MSE quantizer."""

import torch
import pytest

from turboquant.quantizer_mse import TurboQuantMSE


class TestTurboQuantMSE:
    def test_roundtrip_shape(self):
        """Quantize → dequantize should preserve shape."""
        q = TurboQuantMSE(head_dim=64, n_bits=3, layer_idx=0)
        x = torch.randn(2, 4, 10, 64)  # (batch, heads, seq, dim)
        qt = q.quantize(x)
        x_hat = q.dequantize(qt)
        assert x_hat.shape == x.shape

    def test_indices_range(self):
        """Indices should be in [0, 2^b - 1]."""
        for b in [1, 2, 3, 4]:
            q = TurboQuantMSE(head_dim=64, n_bits=b, layer_idx=0)
            x = torch.randn(8, 64)
            qt = q.quantize(x)
            assert qt.indices.max().item() <= (1 << b) - 1
            assert qt.indices.min().item() >= 0

    def test_mse_decreases_with_bits(self):
        """More bits should give lower reconstruction error."""
        x = torch.randn(100, 64)
        mses = []
        for b in [1, 2, 3, 4]:
            q = TurboQuantMSE(head_dim=64, n_bits=b, layer_idx=0)
            qt = q.quantize(x)
            x_hat = q.dequantize(qt)
            mse = ((x - x_hat) ** 2).mean().item()
            mses.append(mse)
        for i in range(len(mses) - 1):
            assert mses[i] > mses[i + 1], f"MSE did not decrease: {mses}"

    def test_normalized_mse_within_bound(self):
        """Normalized MSE should be within the paper's theoretical bound.

        D_mse / ||x||^2 <= (sqrt(3)*pi/2) / 4^b
        """
        import numpy as np
        bound_coeff = np.sqrt(3) * np.pi / 2

        for b in [2, 3, 4]:
            q = TurboQuantMSE(head_dim=64, n_bits=b, layer_idx=0)
            x = torch.randn(500, 64)
            qt = q.quantize(x)
            x_hat = q.dequantize(qt)

            # Normalized MSE per vector
            mse_per_vec = ((x - x_hat) ** 2).sum(dim=-1)  # (500,)
            norm_sq_per_vec = (x ** 2).sum(dim=-1)  # (500,)
            normalized_mse = (mse_per_vec / norm_sq_per_vec).mean().item()

            upper_bound = bound_coeff / (4 ** b)
            # Allow some slack for finite-sample variance
            assert normalized_mse < upper_bound * 1.5, (
                f"b={b}: normalized_mse={normalized_mse:.6f}, bound={upper_bound:.6f}"
            )

    def test_zero_vector(self):
        """Zero vectors should quantize and dequantize to near-zero."""
        q = TurboQuantMSE(head_dim=64, n_bits=3, layer_idx=0)
        x = torch.zeros(2, 64)
        qt = q.quantize(x)
        x_hat = q.dequantize(qt)
        assert torch.allclose(x_hat, torch.zeros_like(x_hat), atol=1e-5)

    def test_deterministic(self):
        """Same input should give same output."""
        q = TurboQuantMSE(head_dim=64, n_bits=3, layer_idx=0)
        x = torch.randn(10, 64)
        qt1 = q.quantize(x)
        qt2 = q.quantize(x)
        x_hat1 = q.dequantize(qt1)
        x_hat2 = q.dequantize(qt2)
        assert torch.allclose(x_hat1, x_hat2)

    def test_4bit_high_fidelity(self):
        """4-bit quantization should have very low error."""
        q = TurboQuantMSE(head_dim=64, n_bits=4, layer_idx=0)
        x = torch.randn(100, 64)
        qt = q.quantize(x)
        x_hat = q.dequantize(qt)
        # Cosine similarity should be very high
        cos_sim = torch.nn.functional.cosine_similarity(x, x_hat, dim=-1).mean()
        assert cos_sim.item() > 0.99, f"4-bit cosine sim too low: {cos_sim.item()}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

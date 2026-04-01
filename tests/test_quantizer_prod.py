"""Tests for TurboQuant_prod (two-stage) quantizer."""

import torch
import math
import pytest

from turboquant.quantizer_prod import TurboQuantProd


class TestTurboQuantProd:
    def test_roundtrip_shape(self):
        """Quantize → dequantize should preserve shape."""
        q = TurboQuantProd(head_dim=64, n_bits=3, layer_idx=0)
        x = torch.randn(2, 4, 10, 64)
        qt = q.quantize(x)
        x_hat = q.dequantize(qt)
        assert x_hat.shape == x.shape

    def test_inner_product_unbiased(self):
        """E[<y, x̃>] should approximately equal <y, x> (unbiased).

        This is the key theoretical guarantee of TurboQuant_prod.
        """
        d = 64
        n_samples = 200
        n_trials = 50

        q = TurboQuantProd(head_dim=d, n_bits=3, layer_idx=0)

        biases = []
        for _ in range(n_trials):
            x = torch.randn(n_samples, d)
            y = torch.randn(n_samples, d)

            qt = q.quantize(x)
            x_hat = q.dequantize(qt)

            true_ip = (x * y).sum(dim=-1)  # (n_samples,)
            est_ip = (x_hat * y).sum(dim=-1)  # (n_samples,)

            # Mean bias across samples
            bias = (est_ip - true_ip).mean().item()
            biases.append(bias)

        mean_bias = sum(biases) / len(biases)
        # Should be close to 0 (unbiased)
        assert abs(mean_bias) < 0.5, f"Inner product bias too large: {mean_bias:.4f}"

    def test_mse_comparable_to_pure_mse(self):
        """TurboQuant_prod should have reasonable reconstruction error."""
        d = 64
        x = torch.randn(200, d)

        q_prod = TurboQuantProd(head_dim=d, n_bits=3, layer_idx=0)
        qt = q_prod.quantize(x)
        x_hat = q_prod.dequantize(qt)
        mse_prod = ((x - x_hat) ** 2).mean().item()

        # Should be finite and positive
        assert 0 < mse_prod < 10.0, f"Unreasonable MSE: {mse_prod}"

    def test_requires_at_least_2_bits(self):
        """TurboQuant_prod needs >= 2 bits."""
        with pytest.raises(AssertionError):
            TurboQuantProd(head_dim=64, n_bits=1, layer_idx=0)

    def test_deterministic(self):
        """Same input should give same output."""
        q = TurboQuantProd(head_dim=64, n_bits=3, layer_idx=0)
        x = torch.randn(10, 64)
        qt1 = q.quantize(x)
        qt2 = q.quantize(x)
        x_hat1 = q.dequantize(qt1)
        x_hat2 = q.dequantize(qt2)
        assert torch.allclose(x_hat1, x_hat2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Tests for TurboQuant KV Cache integration."""

import torch
import pytest

from turboquant.kv_cache import TurboQuantLayer, TurboQuantCache


class TestTurboQuantLayer:
    def test_basic_update(self):
        """Single update should return same tensors (no quantization yet)."""
        layer = TurboQuantLayer(nbits_key=3, nbits_value=2, residual_length=128, layer_idx=0)
        k = torch.randn(1, 2, 10, 64)
        v = torch.randn(1, 2, 10, 64)
        all_k, all_v = layer.update(k, v)
        assert all_k.shape == (1, 2, 10, 64)
        assert all_v.shape == (1, 2, 10, 64)
        assert torch.allclose(all_k, k)

    def test_sequential_updates(self):
        """Multiple updates should accumulate sequence length."""
        layer = TurboQuantLayer(nbits_key=3, nbits_value=2, residual_length=128, layer_idx=0)
        for i in range(5):
            k = torch.randn(1, 2, 10, 64)
            v = torch.randn(1, 2, 10, 64)
            all_k, all_v = layer.update(k, v)
        assert all_k.shape == (1, 2, 50, 64)
        assert layer.get_seq_length() == 50

    def test_quantization_triggers(self):
        """First update should quantize and return originals."""
        layer = TurboQuantLayer(nbits_key=3, nbits_value=2, residual_length=32, layer_idx=0)
        k = torch.randn(1, 2, 50, 64)
        v = torch.randn(1, 2, 50, 64)
        all_k, all_v = layer.update(k, v)
        assert all_k.shape == (1, 2, 50, 64)
        assert len(layer._key_chunks) > 0
        assert torch.allclose(all_k, k)  # First call returns originals

    def test_incremental_generation(self):
        """Simulate auto-regressive generation: one token at a time."""
        layer = TurboQuantLayer(nbits_key=3, nbits_value=2, residual_length=16, layer_idx=0)
        for i in range(50):
            k = torch.randn(1, 2, 1, 64)
            v = torch.randn(1, 2, 1, 64)
            all_k, all_v = layer.update(k, v)
            assert all_k.shape == (1, 2, i + 1, 64)
        assert len(layer._key_chunks) > 0
        assert layer.get_seq_length() == 50

    def test_quantization_preserves_quality(self):
        """Quantized + dequantized keys should be close to originals."""
        layer = TurboQuantLayer(nbits_key=4, nbits_value=4, residual_length=16, layer_idx=0)
        # Store original keys
        all_original_keys = []
        for i in range(50):
            k = torch.randn(1, 2, 1, 64)
            v = torch.randn(1, 2, 1, 64)
            all_original_keys.append(k)
            all_k, all_v = layer.update(k, v)

        original = torch.cat(all_original_keys, dim=-2)
        # Cosine similarity between original and reconstructed
        cos = torch.nn.functional.cosine_similarity(
            original.reshape(-1, 64), all_k.reshape(-1, 64), dim=-1
        )
        # 4-bit should have high fidelity
        assert cos.mean().item() > 0.95, f"Low cosine sim: {cos.mean().item()}"


class TestTurboQuantCache:
    def test_creation(self):
        """Cache should create correct number of layers."""
        class FakeConfig:
            num_hidden_layers = 4

        cache = TurboQuantCache(FakeConfig(), nbits_key=3, nbits_value=2)
        assert len(cache.layers) == 4

    def test_update_api(self):
        """Cache update API should work correctly."""
        class FakeConfig:
            num_hidden_layers = 2

        cache = TurboQuantCache(FakeConfig(), nbits_key=3, nbits_value=2)
        k = torch.randn(1, 2, 5, 64)
        v = torch.randn(1, 2, 5, 64)
        all_k, all_v = cache.update(k, v, layer_idx=0)
        assert all_k.shape == (1, 2, 5, 64)

    def test_multi_layer(self):
        """Different layers should be independent."""
        class FakeConfig:
            num_hidden_layers = 3

        cache = TurboQuantCache(FakeConfig(), nbits_key=3, nbits_value=2)
        # Update layer 0 with 10 tokens
        k0, v0 = torch.randn(1, 2, 10, 64), torch.randn(1, 2, 10, 64)
        cache.update(k0, v0, layer_idx=0)
        # Update layer 1 with 5 tokens
        k1, v1 = torch.randn(1, 2, 5, 64), torch.randn(1, 2, 5, 64)
        cache.update(k1, v1, layer_idx=1)

        assert cache.get_seq_length(0) == 10
        assert cache.get_seq_length(1) == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

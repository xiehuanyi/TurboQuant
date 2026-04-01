"""Tests for Haar random rotation matrix."""

import torch
import pytest

from turboquant.rotation import generate_rotation_matrix


class TestRotationMatrix:
    def test_orthogonality(self):
        """Q^T @ Q should be identity."""
        q = generate_rotation_matrix(64, seed=42)
        identity = torch.eye(64)
        assert torch.allclose(q.T @ q, identity, atol=1e-5)
        assert torch.allclose(q @ q.T, identity, atol=1e-5)

    def test_deterministic_with_seed(self):
        """Same seed should produce same matrix."""
        q1 = generate_rotation_matrix(64, seed=123)
        q2 = generate_rotation_matrix(64, seed=123)
        assert torch.allclose(q1, q2)

    def test_different_seeds_differ(self):
        """Different seeds should produce different matrices."""
        q1 = generate_rotation_matrix(64, seed=1)
        q2 = generate_rotation_matrix(64, seed=2)
        assert not torch.allclose(q1, q2)

    def test_shape(self):
        """Output should have correct shape."""
        for d in [16, 64, 128]:
            q = generate_rotation_matrix(d)
            assert q.shape == (d, d)

    def test_dtype_float32(self):
        """Rotation matrices should be float32 for precision."""
        q = generate_rotation_matrix(64)
        assert q.dtype == torch.float32

    def test_determinant_pm1(self):
        """Determinant should be +1 or -1 (orthogonal matrix)."""
        q = generate_rotation_matrix(64, seed=42)
        det = torch.det(q)
        assert abs(abs(det.item()) - 1.0) < 1e-4

    def test_preserves_norm(self):
        """Rotation should preserve vector norms."""
        q = generate_rotation_matrix(64, seed=42)
        x = torch.randn(64)
        y = q @ x
        assert abs(torch.norm(x).item() - torch.norm(y).item()) < 1e-4

    def test_coordinate_distribution(self):
        """After rotation, coordinates of unit vectors should have mean~0, var~1/d."""
        d = 64
        q = generate_rotation_matrix(d, seed=42)
        n_samples = 10000
        # Generate random unit vectors
        x = torch.randn(n_samples, d)
        x = x / x.norm(dim=1, keepdim=True)
        # Rotate
        y = x @ q.T
        # Check mean and variance of coordinates
        coord_mean = y.mean().item()
        coord_var = y.var().item()
        assert abs(coord_mean) < 0.05, f"Mean too large: {coord_mean}"
        assert abs(coord_var - 1.0 / d) < 0.01, f"Var should be ~{1/d:.4f}, got {coord_var:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

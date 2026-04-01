"""Tests for Lloyd-Max optimal scalar quantizer."""

import numpy as np
import pytest
from scipy.integrate import quad

from turboquant.lloyd_max import beta_pdf, compute_lloyd_max_codebook, _compute_distortion


class TestBetaPDF:
    def test_integrates_to_one(self):
        """The PDF should integrate to 1 over [-1, 1]."""
        for d in [16, 64, 128, 256]:
            integral, _ = quad(lambda x: beta_pdf(x, d), -1, 1)
            assert abs(integral - 1.0) < 1e-6, f"d={d}: integral={integral}"

    def test_symmetric(self):
        """The distribution should be symmetric around 0."""
        for d in [64, 128]:
            for x in [0.01, 0.05, 0.1]:
                assert abs(beta_pdf(x, d) - beta_pdf(-x, d)) < 1e-10

    def test_zero_outside_support(self):
        """PDF should be 0 outside [-1, 1]."""
        assert beta_pdf(1.0, 64) == 0.0
        assert beta_pdf(-1.0, 64) == 0.0
        assert beta_pdf(1.5, 64) == 0.0

    def test_concentrates_with_dimension(self):
        """Higher dimensions should have more concentrated distributions (narrower, taller peak)."""
        # At a point far from 0 (e.g., x=0.3), higher d should have lower density
        val_low_d = beta_pdf(0.3, 16)
        val_high_d = beta_pdf(0.3, 256)
        assert val_high_d < val_low_d


class TestLloydMaxCodebook:
    def test_codebook_shape(self):
        """Codebook should have correct number of levels."""
        for b in [1, 2, 3, 4]:
            centroids, boundaries = compute_lloyd_max_codebook(d=64, b=b)
            assert len(centroids) == 2 ** b
            assert len(boundaries) == 2 ** b + 1

    def test_centroids_sorted(self):
        """Centroids should be in ascending order."""
        for b in [1, 2, 3]:
            centroids, _ = compute_lloyd_max_codebook(d=64, b=b)
            assert np.all(np.diff(centroids) > 0)

    def test_boundaries_sorted(self):
        """Boundaries should be sorted with -1 and 1 at the ends."""
        centroids, boundaries = compute_lloyd_max_codebook(d=64, b=2)
        assert boundaries[0] == -1.0
        assert boundaries[-1] == 1.0
        assert np.all(np.diff(boundaries) > 0)

    def test_centroids_symmetric(self):
        """For symmetric distributions, centroids should be approximately symmetric."""
        centroids, _ = compute_lloyd_max_codebook(d=64, b=2)
        # centroids should be approximately [-c2, -c1, c1, c2]
        n = len(centroids)
        for i in range(n // 2):
            assert abs(centroids[i] + centroids[n - 1 - i]) < 1e-6

    def test_distortion_decreases_with_bits(self):
        """More bits should give lower distortion."""
        distortions = []
        for b in [1, 2, 3, 4]:
            centroids, boundaries = compute_lloyd_max_codebook(d=64, b=b)
            d_val = _compute_distortion(centroids, boundaries, d=64)
            distortions.append(d_val)
        for i in range(len(distortions) - 1):
            assert distortions[i] > distortions[i + 1]

    def test_distortion_within_paper_bound(self):
        """MSE distortion should be within the paper's theoretical bound.

        D_mse <= (sqrt(3) * pi / 2) * (1 / 4^b) ≈ 2.72 / 4^b
        """
        bound_coeff = np.sqrt(3) * np.pi / 2
        for b in [1, 2, 3, 4]:
            centroids, boundaries = compute_lloyd_max_codebook(d=64, b=b)
            distortion = _compute_distortion(centroids, boundaries, d=64)
            upper_bound = bound_coeff / (4 ** b)
            assert distortion <= upper_bound * 1.01, (
                f"b={b}: distortion={distortion:.6f}, bound={upper_bound:.6f}"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

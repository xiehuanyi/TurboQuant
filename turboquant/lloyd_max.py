"""
Lloyd-Max optimal scalar quantizer for the Beta distribution
induced by Haar random rotation on the unit hypersphere.

After applying a Haar random rotation to a unit-norm vector in R^d,
each coordinate follows the distribution:
    f(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2)
supported on [-1, 1].

The Lloyd-Max algorithm iteratively finds optimal centroids and boundaries
that minimize mean squared error for this distribution.
"""

import numpy as np
from scipy.special import gammaln
from scipy.integrate import quad


def beta_pdf(x: float, d: int) -> float:
    """PDF of a single coordinate after Haar random rotation of a unit vector in R^d.

    f(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2)

    Args:
        x: Coordinate value in [-1, 1].
        d: Dimension of the vector space.

    Returns:
        Probability density at x.
    """
    if abs(x) >= 1.0:
        return 0.0
    # Use log-gamma for numerical stability
    log_coeff = gammaln(d / 2) - 0.5 * np.log(np.pi) - gammaln((d - 1) / 2)
    log_val = log_coeff + ((d - 3) / 2) * np.log(1 - x * x)
    return np.exp(log_val)


def _compute_conditional_expectation(a: float, b: float, d: int) -> float:
    """Compute E[X | a <= X <= b] for the Beta distribution.

    Returns the conditional mean of X in the interval [a, b].
    """
    numerator, _ = quad(lambda x: x * beta_pdf(x, d), a, b)
    denominator, _ = quad(lambda x: beta_pdf(x, d), a, b)
    if denominator < 1e-15:
        return (a + b) / 2
    return numerator / denominator


def _compute_distortion(centroids: np.ndarray, boundaries: np.ndarray, d: int) -> float:
    """Compute the total MSE distortion of the quantizer.

    D = sum_i integral_{t_{i-1}}^{t_i} (x - c_i)^2 * f(x) dx
    """
    n = len(centroids)
    total = 0.0
    for i in range(n):
        lo = boundaries[i]
        hi = boundaries[i + 1]
        c = centroids[i]
        val, _ = quad(lambda x: (x - c) ** 2 * beta_pdf(x, d), lo, hi)
        total += val
    return total


def compute_lloyd_max_codebook(
    d: int,
    b: int,
    max_iter: int = 300,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Lloyd-Max optimal scalar quantizer for the rotation-induced distribution.

    Args:
        d: Dimension of the vector space.
        b: Number of bits per coordinate. Codebook has 2^b levels.
        max_iter: Maximum number of Lloyd-Max iterations.
        tol: Convergence tolerance on centroid change.

    Returns:
        centroids: Array of shape (2^b,) with optimal centroid values, sorted.
        boundaries: Array of shape (2^b + 1,) with decision boundaries.
            boundaries[0] = -1, boundaries[-1] = 1.
    """
    n_levels = 1 << b  # 2^b

    # The distribution concentrates around 0 with std ~ 1/sqrt(d).
    # Initialize centroids uniformly in the effective support.
    effective_range = min(1.0, 4.0 / np.sqrt(d))
    centroids = np.linspace(-effective_range, effective_range, n_levels)

    for iteration in range(max_iter):
        # Step 1: Compute Voronoi boundaries (midpoints between adjacent centroids)
        boundaries = np.empty(n_levels + 1)
        boundaries[0] = -1.0
        boundaries[-1] = 1.0
        for i in range(n_levels - 1):
            boundaries[i + 1] = (centroids[i] + centroids[i + 1]) / 2

        # Step 2: Update centroids as conditional expectations
        new_centroids = np.empty(n_levels)
        for i in range(n_levels):
            new_centroids[i] = _compute_conditional_expectation(
                boundaries[i], boundaries[i + 1], d
            )

        # Check convergence
        max_change = np.max(np.abs(new_centroids - centroids))
        centroids = new_centroids

        if max_change < tol:
            break

    # Final boundaries
    boundaries = np.empty(n_levels + 1)
    boundaries[0] = -1.0
    boundaries[-1] = 1.0
    for i in range(n_levels - 1):
        boundaries[i + 1] = (centroids[i] + centroids[i + 1]) / 2

    return centroids, boundaries

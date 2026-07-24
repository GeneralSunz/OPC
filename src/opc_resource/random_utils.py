"""Random utility functions for the simulation."""

import numpy as np


def seeded_generator(seed: int) -> np.random.Generator:
    """Create a numpy random Generator with a fixed seed."""
    return np.random.Generator(np.random.PCG64(seed))


def triangular_sample(
    low: float, mode: float, high: float,
    size: int | tuple = 1, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Sample from a triangular distribution or return fixed value if all bounds equal."""
    if rng is None:
        rng = seeded_generator(42)
    if low == high:
        return np.full(int(size) if isinstance(size, int) else size, low)
    return rng.triangular(low, mode, high, size=int(size) if isinstance(size, int) else size)


def lognormal_multiplier(
    sigma: float, size: int = 1, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Sample a log-normal multiplier with E[xi] = 1.

    Uses ln(xi) ~ N(-sigma^2/2, sigma^2) so that E[xi] = 1.
    """
    if rng is None:
        rng = seeded_generator(42)
    mu = -0.5 * sigma * sigma
    return np.exp(rng.normal(mu, sigma, size=size))


def sample_state(
    current_state: str,
    transition_matrix: dict[str, list[float]],
    states_order: list[str],
    rng: np.random.Generator,
) -> str:
    """Sample the next state from a transition matrix row."""
    row_key = current_state
    if row_key not in transition_matrix:
        # Key enterprises use S5 transition
        row_key = "S5"
    probs = np.array(transition_matrix[row_key], dtype=float)
    probs = probs / probs.sum()  # normalize to handle floating-point drift
    idx = rng.choice(len(probs), p=probs)
    return states_order[idx]

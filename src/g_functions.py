"""
Deterministic time-scaling functions g(t).
"""
import numpy as np
from typing import Callable


def g_constant(T: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    """g(t) = 1.0"""
    def g(t: np.ndarray) -> np.ndarray:
        return np.ones(np.asarray(t).shape, dtype=np.float64)
    return g


def g_sinusoidal(T: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    """g(t) = 1 + 0.25*sin(2*pi*t/T), minimum 0.75, bounded positive."""
    def g(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        return 1.0 + 0.25 * np.sin(2.0 * np.pi * t / T)
    return g


def g_forward_variance(
    m2_grid: np.ndarray, t_grid: np.ndarray, xi0_grid: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """
    g(t) = sqrt(xi_0(t)) / sqrt(m2(t)) where m2(t) = E[<sigma, Y_t>^2].
    Uses piecewise-linear interpolation.
    """
    m2_grid = np.asarray(m2_grid, dtype=np.float64)
    t_grid = np.asarray(t_grid, dtype=np.float64)
    xi0_grid = np.asarray(xi0_grid, dtype=np.float64)

    def g(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        m2 = np.interp(t, t_grid, m2_grid)
        xi0 = np.interp(t, t_grid, xi0_grid)
        return np.sqrt(np.maximum(xi0, 0.0)) / np.sqrt(np.maximum(m2, 1e-30))

    return g

"""
Range-Bearing Measurement Model
────────────────────────────────
z = h(μ, j) + noise,   noise ~ N(0, R)

h(μ, j) = [ √((lx-x)² + (ly-y)²)   ]
           [ atan2(ly-y, lx-x) - θ  ]
"""

import numpy as np
from utils.math_utils import wrap_angle


def expected_measurement(mu: np.ndarray, lm_idx: int) -> np.ndarray:
    x, y, theta = mu[:3]
    lx, ly      = mu[lm_idx], mu[lm_idx + 1]
    dx, dy      = lx - x, ly - y
    r           = np.sqrt(dx**2 + dy**2)
    phi         = wrap_angle(np.arctan2(dy, dx) - theta)
    return np.array([r, phi])


def measurement_jacobian_H(mu: np.ndarray, lm_idx: int) -> np.ndarray:
    n           = len(mu)
    x, y, theta = mu[:3]
    lx, ly      = mu[lm_idx], mu[lm_idx + 1]
    dx, dy      = lx - x, ly - y
    r2          = dx**2 + dy**2
    r           = np.sqrt(r2)
    if r < 1e-9:
        raise ValueError("Landmark coincides with robot — degenerate Jacobian.")
    H = np.zeros((2, n))
    H[0, 0] = -dx/r;    H[0, 1] = -dy/r;   H[0, 2] =  0.0
    H[1, 0] =  dy/r2;   H[1, 1] = -dx/r2;  H[1, 2] = -1.0
    H[0, lm_idx]   =  dx/r;   H[0, lm_idx+1] =  dy/r
    H[1, lm_idx]   = -dy/r2;  H[1, lm_idx+1] =  dx/r2
    return H


def initialize_landmark(mu: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    Initialize landmark position in global frame from robot pose and measurement.
    """
    x, y, theta = mu[:3]
    r, phi      = z
    lx = x + r * np.cos(phi + theta)
    ly = y + r * np.sin(phi + theta)
    return np.array([lx, ly])


def build_measurement_noise(range_std: float, bearing_std: float) -> np.ndarray:
    """Build measurement noise covariance matrix R."""
    return np.diag([range_std**2, bearing_std**2])
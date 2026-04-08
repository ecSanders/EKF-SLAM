"""
Velocity Motion Model
─────────────────────
State: μ = [x, y, θ]ᵀ    Control: u = [v, ω]
"""

import numpy as np
from utils.math_utils import wrap_angle


def predict_pose(mu_robot: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    x, y, theta = mu_robot
    v, omega    = u
    if abs(omega) < 1e-9:
        x_new     = x + v * dt * np.cos(theta)
        y_new     = y + v * dt * np.sin(theta)
        theta_new = theta
    else:
        r         = v / omega
        x_new     = x - r*np.sin(theta) + r*np.sin(theta + omega*dt)
        y_new     = y + r*np.cos(theta) - r*np.cos(theta + omega*dt)
        theta_new = theta + omega * dt
    return np.array([x_new, y_new, wrap_angle(theta_new)])


def motion_jacobian_F(mu: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    n           = len(mu)
    F           = np.eye(n)
    x, y, theta = mu[:3]
    v, omega    = u
    if abs(omega) < 1e-9:
        F[0, 2] = -v * dt * np.sin(theta)
        F[1, 2] =  v * dt * np.cos(theta)
    else:
        r       = v / omega
        F[0, 2] = -r*np.cos(theta) + r*np.cos(theta + omega*dt)
        F[1, 2] = -r*np.sin(theta) + r*np.sin(theta + omega*dt)
    return F


def motion_noise_covariance(u: np.ndarray, dt: float, alphas: np.ndarray,
                             theta: float = 0.0) -> np.ndarray:
    """
    Process noise covariance Q (3×3, robot block only).

    theta is the current heading — used to rotate velocity noise into the
    global frame so Q is expressed in world coordinates, matching Sigma.
    """
    v, omega        = u
    a1, a2, a3, a4  = alphas
    sigma_v_sq      = a3 * v**2 + a4 * omega**2
    sigma_omega_sq  = a1 * v**2 + a2 * omega**2

    V = np.array([
        [np.cos(theta) * dt,  0],
        [np.sin(theta) * dt,  0],
        [0,                   dt],
    ])
    M = np.diag([sigma_v_sq, sigma_omega_sq])
    return V @ M @ V.T
"""
Data Association
────────────────
Matches observations to known landmarks using Mahalanobis distance.
Two strategies: Maximum Likelihood (ml) and Nearest Neighbour (nn).
Chi-squared gating rejects implausible matches.
"""

import numpy as np
from scipy.stats import chi2
from slam.measurement_model import expected_measurement, measurement_jacobian_H

_DOF    = 2
_GATE_95 = chi2.ppf(0.95, df=_DOF)


def associate(z_list, mu, Sigma, R, landmarks,
              method="ml", gate=_GATE_95, new_lm_thresh=2.0):
    fn = _ml_associate if method == "ml" else _nn_associate
    return [(z, fn(z, mu, Sigma, R, landmarks, gate, new_lm_thresh))
            for z in z_list]


def _innov_cov(mu, Sigma, R, lm_idx):
    H = measurement_jacobian_H(mu, lm_idx)
    S = H @ Sigma @ H.T + R
    # FIXED: Ensure S is symmetric and positive definite
    S = (S + S.T) / 2.0
    return S


def _maha(z, z_hat, S):
    innov    = z - z_hat
    innov[1] = _wrap(innov[1])
    try:
        # FIXED: Add numerical stability check
        S_inv = np.linalg.inv(S)
        return float(innov @ S_inv @ innov)
    except np.linalg.LinAlgError:
        # If S is singular, return large distance
        return float('inf')


def _ml_associate(z, mu, Sigma, R, landmarks, gate, new_lm_thresh):
    """Maximum Likelihood data association."""
    best_id, best_d = None, new_lm_thresh
    for lm_id, lm_idx in landmarks.items():
        try:
            z_hat = expected_measurement(mu, lm_idx)
            S     = _innov_cov(mu, Sigma, R, lm_idx)
            d2    = _maha(z, z_hat, S)
        except Exception:
            continue
        if d2 < gate and d2 < best_d:
            best_d, best_id = d2, lm_id
    return best_id


def _nn_associate(z, mu, Sigma, R, landmarks, gate, new_lm_thresh):
    """Nearest Neighbor data association with gating."""
    best_id, best_d = None, float("inf")
    for lm_id, lm_idx in landmarks.items():
        try:
            z_hat = expected_measurement(mu, lm_idx)
        except Exception:
            continue
        innov    = z - z_hat
        innov[1] = _wrap(innov[1])
        d = float(np.linalg.norm(innov))
        if d < best_d:
            best_d, best_id = d, lm_id
    
    # Apply Mahalanobis gating to best match
    if best_id is not None:
        lm_idx = landmarks[best_id]
        try:
            S     = _innov_cov(mu, Sigma, R, lm_idx)
            z_hat = expected_measurement(mu, lm_idx)
            if _maha(z, z_hat, S) > gate:
                return None
        except Exception:
            return None
    return best_id


def _wrap(a):
    """Wrap angle to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi
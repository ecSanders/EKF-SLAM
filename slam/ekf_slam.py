"""
EKF-SLAM  —  Main Class
───────────────────────
State vector: μ = [x, y, θ, lx₁, ly₁, lx₂, ly₂, …]
              Size = 3 + 2·N  (N = known landmarks)
"""

import numpy as np
from loguru import logger

from slam.motion_model import predict_pose, motion_jacobian_F, motion_noise_covariance
from slam.measurement_model import (expected_measurement, measurement_jacobian_H,
                                     initialize_landmark, build_measurement_noise)
from slam.data_association import associate
from utils.math_utils import wrap_angle


class EKFSLAM:
    def __init__(self, config: dict):
        motion_cfg = config["motion"]
        sensor_cfg = config["sensor"]
        ekf_cfg    = config["ekf"]
        da_cfg     = config["data_association"]

        self._alphas = np.array([motion_cfg["alpha1"], motion_cfg["alpha2"],
                                  motion_cfg["alpha3"], motion_cfg["alpha4"]])
        self._R = build_measurement_noise(sensor_cfg["range_noise_std"],
                                           sensor_cfg["bearing_noise_std"])
        self._init_lm_cov   = ekf_cfg["init_landmark_cov"]
        self._da_method     = da_cfg["method"]
        self._da_gate       = da_cfg["gate_threshold"]
        self._new_lm_thresh = da_cfg["new_landmark_threshold"]
        self._max_landmarks = da_cfg.get("max_landmarks", 150)
        # How many predict steps without an observation before a landmark is evicted
        self._evict_after   = da_cfg.get("evict_after_steps", 200)

        self._mu    = np.zeros(3)
        self._Sigma = np.eye(3) * float(ekf_cfg["init_robot_cov"])

        self._landmarks: dict[int, int] = {}   # lm_id → state index
        self._last_seen:  dict[int, int] = {}   # lm_id → step last observed
        self._next_lm_id  = 0
        self._step        = 0                   # global step counter

        self.pose_history: list[np.ndarray] = []

    # ── Properties ───────────────────────────────────────────────

    @property
    def robot_pose(self) -> np.ndarray:
        return self._mu[:3].copy()

    @property
    def landmark_positions(self) -> dict[int, np.ndarray]:
        return {lm_id: self._mu[idx:idx+2].copy()
                for lm_id, idx in self._landmarks.items()}

    @property
    def state_size(self) -> int:
        return len(self._mu)

    @property
    def n_landmarks(self) -> int:
        return len(self._landmarks)

    # ── Predict ──────────────────────────────────────────────────

    def predict(self, u: np.ndarray, dt: float) -> None:
        n       = self.state_size
        F       = motion_jacobian_F(self._mu, u, dt)
        Q_robot = motion_noise_covariance(u, dt, self._alphas, theta=self._mu[2])
        Q_full  = np.zeros((n, n))
        Q_full[:3, :3] = Q_robot

        self._mu[:3] = predict_pose(self._mu[:3], u, dt)
        self._mu[2]  = wrap_angle(self._mu[2])
        self._Sigma  = F @ self._Sigma @ F.T + Q_full

        # FIX 1: Record pose every predict step (not inside update, which
        # may be skipped on steps with no observations).
        self.pose_history.append(self.robot_pose)
        self._step += 1

    # ── Update ───────────────────────────────────────────────────

    def update(self, observations: list[tuple[np.ndarray, int | None]]) -> None:
        for z, lm_id in observations:
            self._update_single(z, lm_id)

    def update_with_association(self, raw_z_list: list[np.ndarray]) -> None:
        associations = associate(
            z_list        = raw_z_list,
            mu            = self._mu,
            Sigma         = self._Sigma,
            R             = self._R,
            landmarks     = self._landmarks,
            method        = self._da_method,
            gate          = self._da_gate,
            new_lm_thresh = self._new_lm_thresh,
        )
        self.update(associations)

        # FIX 2: Evict stale landmarks AFTER processing observations so
        # that newly seen ones aren't evicted on their first step.
        self._evict_stale_landmarks()

    # ── Internal ─────────────────────────────────────────────────

    def _update_single(self, z: np.ndarray, lm_id: int | None) -> None:
        if lm_id is None:
            lm_id = self._next_lm_id
            self._next_lm_id += 1

        if lm_id not in self._landmarks:
            self._add_landmark(z, lm_id)
            return

        # Mark as recently seen
        self._last_seen[lm_id] = self._step

        lm_idx = self._landmarks[lm_id]
        z_hat  = expected_measurement(self._mu, lm_idx)
        innov  = z - z_hat
        innov[1] = wrap_angle(innov[1])

        H = measurement_jacobian_H(self._mu, lm_idx)
        S = H @ self._Sigma @ H.T + self._R
        K = self._Sigma @ H.T @ np.linalg.inv(S)

        self._mu    = self._mu + K @ innov
        self._mu[2] = wrap_angle(self._mu[2])
        n           = self.state_size

        # Joseph form — numerically stable when K is not exact
        I_KH        = np.eye(n) - K @ H
        self._Sigma = I_KH @ self._Sigma @ I_KH.T + K @ self._R @ K.T
        self._Sigma = (self._Sigma + self._Sigma.T) / 2.0   # enforce symmetry

    def _add_landmark(self, z: np.ndarray, lm_id: int) -> None:
        # FIX 2: Instead of a hard drop, evict the stalest landmark first
        # to make room, so the state size stays bounded but the map stays
        # relevant to the robot's current location.
        if self.n_landmarks >= self._max_landmarks:
            evicted = self._evict_oldest()
            if evicted is None:
                logger.debug("[MaxLandmarks] cap reached and nothing to evict — skipping.")
                return

        r, phi  = z
        theta   = self._mu[2]

        lx, ly  = initialize_landmark(self._mu, z)
        self._mu = np.append(self._mu, [lx, ly])
        n        = len(self._mu)

        # Propagate initialisation uncertainty from robot pose + measurement
        G_x = np.array([
            [1, 0, -r * np.sin(phi + theta)],
            [0, 1,  r * np.cos(phi + theta)],
        ])
        G_z = np.array([
            [np.cos(phi + theta), -r * np.sin(phi + theta)],
            [np.sin(phi + theta),  r * np.cos(phi + theta)],
        ])
        Sigma_robot  = self._Sigma[:3, :3]
        landmark_cov = G_x @ Sigma_robot @ G_x.T + G_z @ self._R @ G_z.T

        new_Sigma = np.zeros((n, n))
        new_Sigma[:n-2, :n-2] = self._Sigma
        new_Sigma[n-2:n, n-2:n] = landmark_cov

        # Cross-covariance: robot ↔ new landmark
        new_Sigma[:3,  n-2:n] = Sigma_robot @ G_x.T
        new_Sigma[n-2:n, :3]  = new_Sigma[:3, n-2:n].T

        # Cross-covariance: existing landmarks ↔ new landmark
        for _, idx_other in self._landmarks.items():
            cross = G_x @ self._Sigma[:3, idx_other:idx_other+2]
            new_Sigma[idx_other:idx_other+2, n-2:n] = cross.T
            new_Sigma[n-2:n, idx_other:idx_other+2] = cross

        self._Sigma = new_Sigma
        self._landmarks[lm_id] = n - 2
        self._last_seen[lm_id] = self._step

        logger.info(f"[NewLandmark] id={lm_id}  pos=({lx:.2f},{ly:.2f})  total={self.n_landmarks}")

    # ── Landmark eviction ─────────────────────────────────────────

    def _evict_oldest(self) -> int | None:
        """
        Remove the landmark that was seen least recently.
        Returns the evicted lm_id, or None if there's nothing safe to evict.
        """
        if not self._last_seen:
            return None

        # Pick the landmark with the smallest last-seen step
        victim_id = min(self._last_seen, key=lambda k: self._last_seen[k])
        self._remove_landmark(victim_id)
        return victim_id

    def _evict_stale_landmarks(self) -> None:
        """Remove all landmarks not seen within the eviction window."""
        stale = [
            lm_id for lm_id, last in self._last_seen.items()
            if (self._step - last) > self._evict_after
        ]
        for lm_id in stale:
            logger.debug(f"[Evict] lm_id={lm_id}  unseen for "
                         f"{self._step - self._last_seen[lm_id]} steps")
            self._remove_landmark(lm_id)

    def _remove_landmark(self, lm_id: int) -> None:
        """
        Delete a landmark from the state vector and covariance matrix.

        Removes the two rows/cols corresponding to [lx, ly] and rebuilds
        the index map so all remaining landmark indices stay correct.
        """
        if lm_id not in self._landmarks:
            return

        idx = self._landmarks[lm_id]   # index of lx in state vector
        rows = [idx, idx + 1]          # the two rows/cols to delete

        # Remove from state vector
        self._mu    = np.delete(self._mu,    rows)
        # Remove rows and cols from covariance
        self._Sigma = np.delete(self._Sigma, rows, axis=0)
        self._Sigma = np.delete(self._Sigma, rows, axis=1)

        # Remove from bookkeeping
        del self._landmarks[lm_id]
        del self._last_seen[lm_id]

        # Shift all landmark indices that were above the deleted slot
        for lid in self._landmarks:
            if self._landmarks[lid] > idx:
                self._landmarks[lid] -= 2
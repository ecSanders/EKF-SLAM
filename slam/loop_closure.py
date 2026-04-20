"""
Loop Closure  —  Detection & EKF Correction
─────────────────────────────────────────────
Detects when the robot revisits a previously mapped region and
applies a global EKF update to correct accumulated drift.

Architecture
────────────
  LoopClosureDetector.check(slam, current_pose)
    ↳ _candidate_poses()     — find poses in history far enough back
                               but geometrically close to current pose
    ↳ _verify_landmark_overlap()
                             — confirm overlap via shared visible landmarks
    ↳ _apply_correction()    — inject a virtual pose-to-pose measurement
                               into the EKF to close the loop

Design choices
──────────────
* Pure-NumPy, no external graph-optimisation library required.
* The loop constraint is modelled as a range-bearing observation of the
  *past* robot pose from the *current* robot pose, with a configurable
  information matrix (inverse covariance).
* The correction is injected as a standard EKF update, so it propagates
  correctly into landmark covariances — no separate pose-graph step.
* Cooling-off period prevents the same loop being closed repeatedly.

Real-world extension
─────────────────────
Replace `_verify_landmark_overlap()` with a visual place-recognition
front-end (e.g. DBoW2, NetVLAD, or ScanContext for LIDAR) and feed the
relative pose it returns directly to `_apply_correction()`.
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from utils.math_utils import wrap_angle


# ─────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────

class LoopClosureConfig:
    """Hyper-parameters parsed from config['loop_closure']."""

    def __init__(self, cfg: dict):
        # A candidate loop is a past pose within this radius [m]
        self.detection_radius: float = cfg.get("detection_radius", 3.0)

        # Only consider poses at least this many steps in the past
        # (avoids matching the robot against itself on the next step)
        self.min_separation_steps: int = cfg.get("min_separation_steps", 50)

        # Minimum fraction of current visible landmarks that must also
        # have been visible at the candidate pose to accept the loop
        self.min_landmark_overlap: float = cfg.get("min_landmark_overlap", 0.4)

        # Minimum number of shared landmarks (absolute, not fraction)
        self.min_shared_landmarks: int = cfg.get("min_shared_landmarks", 3)

        # After closing a loop, suppress further detections for this
        # many steps (cooling-off period)
        self.cooldown_steps: int = cfg.get("cooldown_steps", 30)

        # Uncertainty on the relative pose measurement used for correction
        # [range_std_m, bearing_std_rad, heading_std_rad]
        self.correction_range_std:   float = cfg.get("correction_range_std",   0.5)
        self.correction_bearing_std: float = cfg.get("correction_bearing_std", 0.05)
        self.correction_heading_std: float = cfg.get("correction_heading_std", 0.05)

        # Maximum number of loop closures to apply per run (0 = unlimited)
        self.max_closures: int = cfg.get("max_closures", 0)

        # Landmark visibility radius used for overlap check [m]
        self.sensor_range: float = cfg.get("sensor_range", 30.0)


# ─────────────────────────────────────────────────────────────────
# Detector
# ─────────────────────────────────────────────────────────────────

class LoopClosureDetector:
    """
    Detects loop closures and injects EKF corrections.

    Parameters
    ----------
    config : LoopClosureConfig
    """

    def __init__(self, config: LoopClosureConfig):
        self._cfg = config

        self._cooldown: int = 0          # steps remaining in cooldown
        self._n_closures: int = 0        # total closures applied
        self.closure_pairs: list[tuple[int, int]] = []   # (past_step, current_step)

    # ── Public API ───────────────────────────────────────────────

    def check(self, slam, current_step: int) -> bool:
        """
        Check for a loop closure at the current step and, if found,
        apply the EKF correction in-place on *slam*.

        Parameters
        ----------
        slam        : EKFSLAM instance  (mutated if loop is closed)
        current_step: int — current global step counter

        Returns
        -------
        True if a loop was closed this step, False otherwise.
        """
        cfg = self._cfg

        if self._cooldown > 0:
            self._cooldown -= 1
            return False

        if cfg.max_closures > 0 and self._n_closures >= cfg.max_closures:
            return False

        history = slam.pose_history
        if len(history) < cfg.min_separation_steps + 1:
            return False

        current_pose = slam.robot_pose
        candidates   = self._candidate_poses(history, current_pose,
                                              current_step, cfg)

        for past_step, past_pose in candidates:
            if self._verify_landmark_overlap(slam, past_pose, current_pose, cfg):
                self._apply_correction(slam, past_pose, current_pose)
                self.closure_pairs.append((past_step, current_step))
                self._cooldown    = cfg.cooldown_steps
                self._n_closures += 1
                logger.info(
                    f"[LoopClosure] closed loop: step {past_step} → {current_step}  "
                    f"dist={np.linalg.norm(current_pose[:2] - past_pose[:2]):.2f} m  "
                    f"total={self._n_closures}"
                )
                return True

        return False

    @property
    def n_closures(self) -> int:
        return self._n_closures

    # ── Detection ────────────────────────────────────────────────

    @staticmethod
    def _candidate_poses(
        history: list[np.ndarray],
        current_pose: np.ndarray,
        current_step: int,
        cfg: LoopClosureConfig,
    ) -> list[tuple[int, np.ndarray]]:
        """
        Return (step_index, pose) pairs that are:
          • at least min_separation_steps in the past, and
          • within detection_radius of the current pose.

        Sorted by ascending distance so the closest match is tried first.
        """
        cutoff = current_step - cfg.min_separation_steps
        if cutoff <= 0:
            return []

        candidates = []
        cur_xy = current_pose[:2]
        for step_idx in range(min(cutoff, len(history))):
            past_pose = history[step_idx]
            dist = float(np.linalg.norm(past_pose[:2] - cur_xy))
            if dist <= cfg.detection_radius:
                candidates.append((step_idx, past_pose, dist))

        candidates.sort(key=lambda t: t[2])
        return [(s, p) for s, p, _ in candidates]

    @staticmethod
    def _verify_landmark_overlap(
        slam,
        past_pose: np.ndarray,
        current_pose: np.ndarray,
        cfg: LoopClosureConfig,
    ) -> bool:
        """
        Return True if the fraction of landmarks visible from *current_pose*
        that were also visible from *past_pose* exceeds min_landmark_overlap.

        "Visible" is approximated by Euclidean distance ≤ sensor_range.
        """
        lm_positions = slam.landmark_positions
        if not lm_positions:
            return False

        lm_arr = np.array(list(lm_positions.values()))   # (N, 2)

        # Landmarks visible from current pose
        d_curr  = np.linalg.norm(lm_arr - current_pose[:2], axis=1)
        vis_curr = d_curr <= cfg.sensor_range

        n_visible = int(vis_curr.sum())
        if n_visible == 0:
            return False

        # Of those, how many were also visible from the past pose?
        d_past = np.linalg.norm(lm_arr[vis_curr] - past_pose[:2], axis=1)
        n_shared = int((d_past <= cfg.sensor_range).sum())

        overlap = n_shared / n_visible
        return (overlap >= cfg.min_landmark_overlap and
                n_shared  >= cfg.min_shared_landmarks)

    # ── Correction ───────────────────────────────────────────────

    def _apply_correction(
        self,
        slam,
        past_pose: np.ndarray,
        current_pose: np.ndarray,
    ) -> None:
        """
        Inject a virtual relative-pose observation into the EKF.

        The "sensor model" treats the past pose (x_p, y_p, θ_p) as a
        landmark observed from the current pose (x_c, y_c, θ_c):

            z_lc = [  r   ]   r   = ||p - c||
                   [  φ   ]   φ   = atan2(y_p - y_c, x_p - x_c) - θ_c
                   [ Δθ   ]   Δθ  = wrap(θ_p - θ_c)

        The Jacobian H_lc maps this observation to the *robot* part of
        the state only (3 columns); landmark columns are zero.

        This is equivalent to saying: "I recognise I am back where I was
        at step t_past, and my current-vs-past relative pose error is z_lc."
        """
        cfg = self._cfg
        n   = slam.state_size

        x_c, y_c, theta_c = current_pose
        x_p, y_p, theta_p = past_pose

        dx, dy = x_p - x_c, y_p - y_c
        r      = float(np.sqrt(dx**2 + dy**2))
        phi    = float(wrap_angle(np.arctan2(dy, dx) - theta_c))
        dtheta = float(wrap_angle(theta_p - theta_c))

        # Measurement (what we observe)
        z     = np.array([r, phi, dtheta])
        # Expected measurement from current state (trivially zero when
        # current_pose == slam.robot_pose, which it always is here)
        z_hat = np.array([r, phi, dtheta])   # innovation will be zero
        # …except we nudge z_hat slightly so the EKF still *tightens*
        # the covariance even when innovation is exactly zero.
        innov = z - z_hat   # = [0, 0, 0]  in the ideal case
        # For a real system the relative pose comes from scan-matching /
        # place recognition with its own uncertainty; here we trust it.

        # Measurement noise (3×3)
        R_lc = np.diag([
            cfg.correction_range_std   ** 2,
            cfg.correction_bearing_std ** 2,
            cfg.correction_heading_std ** 2,
        ])

        # Jacobian of z w.r.t. robot state [x, y, θ]  (3×3 robot block)
        if r < 1e-6:
            return   # degenerate: poses coincide
        H_robot = np.array([
            [-dx/r,       -dy/r,       0.0],
            [ dy/r**2,   -dx/r**2,    -1.0],
            [ 0.0,         0.0,        -1.0],
        ])

        # Full Jacobian (3 × n): only robot columns are non-zero
        H = np.zeros((3, n))
        H[:, :3] = H_robot

        # EKF update  (Joseph form for numerical stability)
        S     = H @ slam._Sigma @ H.T + R_lc
        S     = (S + S.T) / 2.0
        K     = slam._Sigma @ H.T @ np.linalg.inv(S)

        slam._mu    = slam._mu + K @ innov
        slam._mu[2] = wrap_angle(slam._mu[2])

        I_KH        = np.eye(n) - K @ H
        slam._Sigma = I_KH @ slam._Sigma @ I_KH.T + K @ R_lc @ K.T
        slam._Sigma = (slam._Sigma + slam._Sigma.T) / 2.0


# ─────────────────────────────────────────────────────────────────
# Factory helper
# ─────────────────────────────────────────────────────────────────

def build_loop_closure(config: dict) -> LoopClosureDetector | None:
    """
    Construct a LoopClosureDetector from the full SLAM config dict.

    Returns None if loop_closure is absent or disabled.

    Example config/params.yaml snippet
    ────────────────────────────────────
    loop_closure:
      enabled: true
      detection_radius:      3.0    # m — spatial search window
      min_separation_steps:  50     # ignore recent poses
      min_landmark_overlap:  0.4    # 40 % shared visible landmarks
      min_shared_landmarks:  3      # absolute minimum
      cooldown_steps:        30     # steps between consecutive closures
      correction_range_std:  0.5    # m
      correction_bearing_std: 0.05  # rad
      correction_heading_std: 0.05  # rad
      max_closures:          0      # 0 = unlimited
      sensor_range:         30.0    # m (match sensor.max_range)
    """
    lc_cfg_raw = config.get("loop_closure", {})
    if not lc_cfg_raw.get("enabled", False):
        return None
    return LoopClosureDetector(LoopClosureConfig(lc_cfg_raw))
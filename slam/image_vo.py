"""
Real-Image Visual Odometry  —  ORB + Lucas-Kanade Optical Flow
───────────────────────────────────────────────────────────────
Reads actual image frames from a folder (jpg / png) and estimates
the robot's planar motion (v, ω) using classical computer vision:

  1. Detect ORB keypoints in the first/refreshed frame
  2. Track them forward with Lucas-Kanade pyramid optical flow
  3. Reject outliers with a RANSAC essential-matrix decomposition
  4. Recover metric (v, ω) via the known camera height (ground-plane VO)

Drop-in replacement for the synthetic VisualOdometry:
    Both expose  .update(robot_pose, dt) → (float, float)
    and the diagnostics  .inlier_ratio / .n_tracked / .last_v / .last_omega

The class is deliberately decoupled from the SLAM state — it only
receives robot_pose so it can optionally log it; motion estimation
uses only the image sequence.

Frame source
────────────
ImageFrameSource reads a sorted list of images from a directory.
Accepted extensions: .jpg  .jpeg  .png  .bmp  .tiff  .tif
Frames are served one-per-.next() call; when exhausted it returns None
and sets .finished = True.

Usage in config/params.yaml
────────────────────────────
visual_odometry:
  enabled: true
  mode: real               # "real" → use this module; "synthetic" (default)
  image_dir: data/frames   # path to the folder of images

  # Camera intrinsics (REQUIRED for real mode — calibrate your camera)
  fx: 458.654
  fy: 457.296
  cx: 367.215
  cy: 248.375

  # ORB detector
  n_features:        500    # max keypoints per frame
  orb_scale_factor:  1.2    # pyramid scale
  orb_n_levels:      8      # pyramid levels

  # LK optical flow
  lk_win_size:       21     # tracking window (px, per side)
  lk_max_level:      3      # pyramid levels for LK
  lk_max_iter:       30     # max LK iterations
  lk_epsilon:        0.01   # LK convergence criterion

  # Re-detect keypoints when tracked count drops below this fraction
  redetect_threshold: 0.5   # of n_features

  # Essential-matrix RANSAC (cv2.findEssentialMat)
  ransac_threshold_px: 1.0  # reprojection error threshold [px]
  min_inliers:         8    # minimum inliers to accept the motion

  # Metric scale recovery  (same as synthetic mode)
  use_ground_plane: true
  camera_height_m:  1.5     # [m]

  # Output noise (calibration / model residuals)
  v_noise_std:     0.0
  omega_noise_std: 0.0

  # Fusion weight (same meaning as synthetic mode)
  weight: 0.5
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from utils.math_utils import wrap_angle


# ─────────────────────────────────────────────────────────────────
# Frame source
# ─────────────────────────────────────────────────────────────────

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


class ImageFrameSource:
    """
    Iterates over sorted image files in a directory.

    Parameters
    ----------
    image_dir : str | Path
        Folder containing the images.  Subdirectories are ignored.
    grayscale : bool
        If True (default), images are returned as single-channel uint8.

    Attributes
    ----------
    finished : bool  — True once all frames have been consumed.
    n_frames : int   — Total number of frames found.
    frame_idx : int  — Index of the *next* frame to be served.
    """

    def __init__(self, image_dir: str | Path, grayscale: bool = True):
        self._dir       = Path(image_dir)
        self._grayscale = grayscale

        if not self._dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self._dir.resolve()}\n"
                "Set  visual_odometry.image_dir  in config/params.yaml."
            )

        self._paths: list[Path] = sorted(
            p for p in self._dir.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )

        if not self._paths:
            raise ValueError(
                f"No images found in {self._dir} "
                f"(looked for {', '.join(sorted(_IMAGE_EXTS))})"
            )

        self.n_frames:  int  = len(self._paths)
        self.frame_idx: int  = 0
        self.finished:  bool = False

        logger.info(f"[ImageFrameSource] Found {self.n_frames} frames in {self._dir}")

    def next(self) -> np.ndarray | None:
        """
        Return the next frame as a NumPy array, or None if exhausted.

        Returns
        -------
        frame : (H, W) uint8 if grayscale else (H, W, 3) uint8, or None.
        """
        if self.frame_idx >= self.n_frames:
            self.finished = True
            return None

        path  = self._paths[self.frame_idx]
        flags = cv2.IMREAD_GRAYSCALE if self._grayscale else cv2.IMREAD_COLOR
        frame = cv2.imread(str(path), flags)

        if frame is None:
            logger.warning(f"[ImageFrameSource] Could not read {path} — skipping.")
            self.frame_idx += 1
            return self.next()

        self.frame_idx += 1
        return frame

    def peek_shape(self) -> tuple[int, int]:
        """Return (height, width) of the first frame without advancing."""
        frame = cv2.imread(str(self._paths[0]), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise RuntimeError(f"Cannot read first frame: {self._paths[0]}")
        return frame.shape[:2]

    def __len__(self) -> int:
        return self.n_frames

    def __repr__(self) -> str:
        return (f"ImageFrameSource(dir={self._dir}, "
                f"n_frames={self.n_frames}, idx={self.frame_idx})")


# ─────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────

class RealVOConfig:
    """Hyper-parameters for the real-image VO pipeline."""

    def __init__(self, cfg: dict):
        # Camera intrinsics
        self.fx: float = cfg.get("fx", 320.0)
        self.fy: float = cfg.get("fy", 320.0)
        self.cx: float = cfg.get("cx", 320.0)
        self.cy: float = cfg.get("cy", 240.0)

        # ORB detector
        self.n_features:       int   = cfg.get("n_features",       500)
        self.orb_scale_factor: float = cfg.get("orb_scale_factor", 1.2)
        self.orb_n_levels:     int   = cfg.get("orb_n_levels",     8)

        # LK optical flow
        self.lk_win_size:  int   = cfg.get("lk_win_size",  21)
        self.lk_max_level: int   = cfg.get("lk_max_level", 3)
        self.lk_max_iter:  int   = cfg.get("lk_max_iter",  30)
        self.lk_epsilon:   float = cfg.get("lk_epsilon",   0.01)

        # Re-detect when tracked count < redetect_threshold * n_features
        self.redetect_threshold: float = cfg.get("redetect_threshold", 0.5)

        # Essential-matrix RANSAC
        self.ransac_threshold_px: float = cfg.get("ransac_threshold_px", 1.0)
        self.min_inliers:         int   = cfg.get("min_inliers",         8)

        # Scale recovery
        self.use_ground_plane: bool  = cfg.get("use_ground_plane", True)
        self.cam_height:       float = cfg.get("camera_height_m",  1.5)

        # Output noise
        self.v_noise_std:     float = cfg.get("v_noise_std",     0.0)
        self.omega_noise_std: float = cfg.get("omega_noise_std", 0.0)

        # Image source
        self.image_dir: str = cfg.get("image_dir", "data/frames")

    @property
    def K(self) -> np.ndarray:
        """Camera intrinsic matrix (3×3)."""
        return np.array([
            [self.fx,  0.0,    self.cx],
            [0.0,      self.fy, self.cy],
            [0.0,      0.0,     1.0   ],
        ])


# ─────────────────────────────────────────────────────────────────
# Real-image VO class
# ─────────────────────────────────────────────────────────────────

class RealImageVO:
    """
    Monocular ground-plane visual odometry using real image frames.

    Same public interface as the synthetic VisualOdometry:
        .update(robot_pose, dt) → (v, ω)
        .inlier_ratio, .n_tracked, .last_v, .last_omega

    Parameters
    ----------
    config   : RealVOConfig
    source   : ImageFrameSource
    rng_seed : int  — for optional output-noise reproducibility
    """

    def __init__(self, config: RealVOConfig, source: ImageFrameSource,
                 rng_seed: int = 0):
        self._cfg    = config
        self._source = source
        self._rng    = np.random.default_rng(rng_seed)

        # Build LK termination criteria once
        self._lk_criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            config.lk_max_iter,
            config.lk_epsilon,
        )
        self._lk_params = dict(
            winSize  = (config.lk_win_size, config.lk_win_size),
            maxLevel = config.lk_max_level,
            criteria = self._lk_criteria,
        )

        # Build ORB detector
        self._orb = cv2.ORB_create(
            nfeatures   = config.n_features,
            scaleFactor = config.orb_scale_factor,
            nlevels     = config.orb_n_levels,
        )

        # Previous-frame state
        self._prev_frame: np.ndarray | None = None
        self._prev_pts:   np.ndarray | None = None   # (N,1,2) float32

        # Diagnostics
        self.inlier_ratio: float = 1.0
        self.n_tracked:    int   = 0
        self.last_v:       float = 0.0
        self.last_omega:   float = 0.0
        self.finished:     bool  = False

    # ── Public API ───────────────────────────────────────────────

    def update(self, robot_pose: np.ndarray, dt: float) -> tuple[float, float]:
        """
        Consume the next image frame and return (v, ω) estimate.

        Parameters
        ----------
        robot_pose : (3,) array — current [x, y, θ] estimate (not used
                     for image processing; kept for interface compatibility).
        dt         : float — time between frames [s].

        Returns
        -------
        (v, ω) : floats — linear [m/s] and angular [rad/s] velocity.
        """
        frame = self._source.next()

        if frame is None:
            self.finished = True
            logger.debug("[RealImageVO] Frame source exhausted.")
            return self.last_v, self.last_omega

        if self._prev_frame is None:
            # First frame — detect keypoints, nothing to track yet
            self._prev_pts   = self._detect(frame)
            self._prev_frame = frame
            return 0.0, 0.0

        # ── 1. Track keypoints from previous to current frame ───
        curr_pts, mask_tracked = self._track(self._prev_frame, frame,
                                              self._prev_pts)

        self.n_tracked = int(mask_tracked.sum())

        if self.n_tracked < self._cfg.min_inliers:
            logger.debug(f"[RealImageVO] Only {self.n_tracked} points tracked "
                         f"— re-detecting and holding last velocity.")
            self._prev_pts   = self._detect(frame)
            self._prev_frame = frame
            return self.last_v, self.last_omega

        prev_good = self._prev_pts[mask_tracked]
        curr_good = curr_pts[mask_tracked]

        # ── 2. Estimate essential matrix + recover relative pose ─
        v_est, omega_est, inlier_ratio = self._estimate_motion(
            prev_good, curr_good, dt
        )

        self.inlier_ratio = inlier_ratio
        self.last_v       = v_est
        self.last_omega   = omega_est

        # ── 3. Re-detect if tracked count getting low ────────────
        redetect_n = int(self._cfg.redetect_threshold * self._cfg.n_features)
        if self.n_tracked < redetect_n:
            self._prev_pts = self._detect(frame)
        else:
            self._prev_pts = curr_good.reshape(-1, 1, 2)

        self._prev_frame = frame
        return v_est, omega_est

    # ── Feature detection ────────────────────────────────────────

    def _detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect ORB keypoints and return them as a (N,1,2) float32 array
        suitable for cv2.calcOpticalFlowPyrLK.
        """
        kps = self._orb.detect(frame, None)
        if not kps:
            # Fallback: Shi-Tomasi corners if ORB finds nothing
            pts = cv2.goodFeaturesToTrack(
                frame,
                maxCorners  = self._cfg.n_features,
                qualityLevel = 0.01,
                minDistance  = 7,
            )
            return pts if pts is not None else np.empty((0, 1, 2), dtype=np.float32)

        pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        return pts.reshape(-1, 1, 2)

    # ── Optical flow tracking ────────────────────────────────────

    def _track(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        prev_pts:   np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Lucas-Kanade pyramid optical flow from prev_frame to curr_frame.

        Returns
        -------
        curr_pts     : (N,1,2) float32 — tracked positions in current frame
        mask_tracked : (N,) bool       — True for successfully tracked points
        """
        if prev_pts is None or len(prev_pts) == 0:
            return np.empty((0, 1, 2), dtype=np.float32), np.zeros(0, dtype=bool)

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_frame, curr_frame,
            prev_pts.astype(np.float32),
            None,
            **self._lk_params,
        )

        mask = (status.ravel() == 1)

        # Remove points that drifted outside the image boundary
        if curr_pts is not None and len(curr_pts):
            h, w   = curr_frame.shape[:2]
            pts_sq = curr_pts.reshape(-1, 2)
            in_bounds = (
                (pts_sq[:, 0] >= 0) & (pts_sq[:, 0] < w) &
                (pts_sq[:, 1] >= 0) & (pts_sq[:, 1] < h)
            )
            mask = mask & in_bounds

        return (curr_pts if curr_pts is not None
                else np.empty((0, 1, 2), dtype=np.float32)), mask

    # ── Motion estimation ─────────────────────────────────────────

    def _estimate_motion(
        self,
        prev_pts: np.ndarray,
        curr_pts: np.ndarray,
        dt: float,
    ) -> tuple[float, float, float]:
        """
        Recover (v, ω) from matched point pairs via the essential matrix.

        Steps
        -----
        1. Undistort/normalise points using K.
        2. Compute essential matrix E with RANSAC.
        3. Decompose E → (R, t) — four candidate solutions; pick the one
           with the most points in front of both cameras (cheirality check).
        4. Extract in-plane rotation dθ and forward translation tx.
        5. Recover metric scale from known camera height.
        6. Convert (dx, dθ) → (v, ω).

        Returns
        -------
        (v_est, omega_est, inlier_ratio)
        """
        cfg = self._cfg
        K   = cfg.K

        # ── 1. Flatten to (N,2) ──────────────────────────────────
        p1 = prev_pts.reshape(-1, 2).astype(np.float64)
        p2 = curr_pts.reshape(-1, 2).astype(np.float64)

        if len(p1) < cfg.min_inliers:
            return self.last_v, self.last_omega, 0.0

        # ── 2. Essential matrix ──────────────────────────────────
        E, inlier_mask = cv2.findEssentialMat(
            p1, p2, K,
            method    = cv2.RANSAC,
            prob      = 0.999,
            threshold = cfg.ransac_threshold_px,
        )

        if E is None or inlier_mask is None:
            return self.last_v, self.last_omega, 0.0

        n_inliers    = int(inlier_mask.sum())
        inlier_ratio = n_inliers / max(len(p1), 1)

        if n_inliers < cfg.min_inliers:
            return self.last_v, self.last_omega, inlier_ratio

        # ── 3. Recover R, t ─────────────────────────────────────
        # recoverPose returns the R,t that satisfies cheirality for the
        # most inliers (points in front of both cameras).
        _, R, t, pose_mask = cv2.recoverPose(
            E,
            p1[inlier_mask.ravel() == 1],
            p2[inlier_mask.ravel() == 1],
            K,
        )

        # ── 4. Extract planar components ─────────────────────────
        # t is a unit vector (scale is unknown from monocular vision).
        # R is the 3D rotation; extract the yaw component for ω.
        tx = float(t[2, 0])   # forward  (camera looks along +Z)
        tz = float(t[0, 0])   # lateral

        # Yaw from rotation matrix  (small-angle approximation works
        # well for planar motion between consecutive frames)
        dtheta = float(np.arctan2(R[1, 0], R[0, 0]))

        # ── 5. Metric scale ──────────────────────────────────────
        # Ground-plane VO: the camera is at known height h above the
        # flat ground.  The translation unit vector is scaled by h / t_y
        # where t_y is the vertical component (up in world = -Y camera).
        # For small pitch angles this reduces to scale ≈ h.
        if cfg.use_ground_plane:
            ty = float(t[1, 0])    # vertical translation (unit vector)
            scale = cfg.cam_height / max(abs(ty), 1e-4)
        else:
            scale = 1.0

        dx_metric = tx * scale    # forward motion [m]

        # ── 6. Velocities ────────────────────────────────────────
        v_raw     = dx_metric / max(dt, 1e-6)
        omega_raw = wrap_angle(dtheta) / max(dt, 1e-6)

        # Optional calibration noise
        rng = self._rng
        v_est     = v_raw     + rng.normal(0, cfg.v_noise_std)
        omega_est = omega_raw + rng.normal(0, cfg.omega_noise_std)

        return float(v_est), float(omega_est), float(inlier_ratio)


# ─────────────────────────────────────────────────────────────────
# Factory helper
# ─────────────────────────────────────────────────────────────────

def build_real_image_vo(config: dict) -> RealImageVO | None:
    """
    Construct a RealImageVO from the full SLAM config dict.

    Returns None if:
      - visual_odometry section is absent or disabled, OR
      - visual_odometry.mode != "real"

    Raises FileNotFoundError / ValueError if image_dir is invalid.
    """
    vo_raw = config.get("visual_odometry", {})
    if not vo_raw.get("enabled", False):
        return None
    if vo_raw.get("mode", "synthetic") != "real":
        return None

    cfg    = RealVOConfig(vo_raw)
    source = ImageFrameSource(cfg.image_dir)
    return RealImageVO(cfg, source)
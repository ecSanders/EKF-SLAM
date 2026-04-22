"""
Visual Odometry  —  Feature-Tracking Pipeline
──────────────────────────────────────────────
Estimates the robot's planar motion (v, ω) from consecutive synthetic
"camera frames" by tracking feature points.

Architecture
────────────
  VisualOdometry.update(robot_pose, dt)
    ↳ generate_features()      — project world features into image
    ↳ _track_features()        — propagate last frame's points with noise
    ↳ _estimate_motion()       — 5-point / homography → R, t (planar)
    ↳ returns (v, ω) estimate

Real-world drop-in replacement
───────────────────────────────
Replace `_generate_frame()` with calls to OpenCV's
`cv2.goodFeaturesToTrack` / `cv2.calcOpticalFlowPyrLK` on real images,
then call `_estimate_motion()` with the matched (pts_prev, pts_curr) pair.
Everything downstream is identical.

The module is intentionally self-contained — it imports only NumPy and
the project's own `wrap_angle`, so it works without OpenCV for simulation.
"""

from __future__ import annotations

import numpy as np
from utils.math_utils import wrap_angle


# ─────────────────────────────────────────────────────────────────
# Configuration dataclass
# ─────────────────────────────────────────────────────────────────

class VOConfig:
    """Hyper-parameters parsed from config['visual_odometry']."""

    def __init__(self, cfg: dict):
        # Camera intrinsics (pinhole, image coords centred at (cx, cy))
        self.fx: float = cfg.get("fx", 320.0)          # focal length x (px)
        self.fy: float = cfg.get("fy", 320.0)          # focal length y (px)
        self.cx: float = cfg.get("cx", 320.0)          # principal point x
        self.cy: float = cfg.get("cy", 240.0)          # principal point y
        self.img_w: int = cfg.get("img_width",  640)
        self.img_h: int = cfg.get("img_height", 480)

        # Camera mounting relative to robot (body → camera)
        self.cam_height: float = cfg.get("camera_height_m", 1.5)  # metres above ground

        # Feature tracking quality
        self.n_features:  int   = cfg.get("n_features",  80)
        self.pixel_noise: float = cfg.get("pixel_noise_std", 0.5)  # px

        # Outlier rejection — RANSAC-like inlier threshold (px)
        self.ransac_thr: float = cfg.get("ransac_threshold_px", 2.0)
        self.min_inliers: int  = cfg.get("min_inliers", 12)

        # VO scale recovery from known camera height
        self.use_ground_plane: bool = cfg.get("use_ground_plane", True)

        # Noise injected on the recovered (v, ω) before returning
        # (models calibration errors, homography degeneracy, etc.)
        self.v_noise_std:     float = cfg.get("v_noise_std",     0.05)
        self.omega_noise_std: float = cfg.get("omega_noise_std", 0.02)

        # World features used in simulation (set externally for VP dataset)
        self.world_features: np.ndarray | None = None


# ─────────────────────────────────────────────────────────────────
# Core class
# ─────────────────────────────────────────────────────────────────

class VisualOdometry:
    """
    Monocular ground-plane visual odometry for a planar robot.

    Parameters
    ----------
    config : VOConfig
        Parsed VO hyper-parameters.
    seed : int, optional
        RNG seed for reproducible simulation noise.
    """

    def __init__(self, config: VOConfig, seed: int = 0):
        self._cfg   = config
        self._rng   = np.random.default_rng(seed)

        # Previous-frame bookkeeping
        self._prev_pts_world: np.ndarray | None = None  # (N,2) world-XY
        self._prev_pose:      np.ndarray | None = None  # [x, y, θ]

        # Diagnostics (read-only from outside)
        self.inlier_ratio: float = 1.0
        self.n_tracked:    int   = 0
        self.last_v:       float = 0.0
        self.last_omega:   float = 0.0

    # ── Public API ───────────────────────────────────────────────

    def update(self, robot_pose: np.ndarray, dt: float) -> tuple[float, float]:
        """
        Estimate (v, ω) from synthetic visual flow.

        Parameters
        ----------
        robot_pose : (3,) array — [x, y, θ] ground truth (or best estimate)
            Used in simulation to project world features into the frame.
        dt : float — time between frames (seconds).

        Returns
        -------
        (v, ω) : floats — linear and angular velocity estimates.
        """
        # Generate current-frame feature observations (image coordinates)
        pts_img_curr, pts_world = self._generate_frame(robot_pose)

        if (self._prev_pts_world is None
                or self._prev_pose is None
                or len(pts_world) < self._cfg.min_inliers):
            # First frame — nothing to compare against yet
            self._prev_pts_world = pts_world
            self._prev_pose      = robot_pose.copy()
            return 0.0, 0.0

        # Project *previous* world points into current image  →  synthetic flow
        pts_img_prev = self._project(self._prev_pts_world, robot_pose)

        # Keep only points visible in both frames
        mask_prev = self._in_image(pts_img_prev)
        mask_curr = self._in_image(pts_img_curr[:len(pts_img_prev)])

        # Align arrays (pts_world may differ in length from prev)
        n_match = min(len(pts_world), len(self._prev_pts_world))
        mask = mask_prev[:n_match] & mask_curr[:n_match]

        self.n_tracked = int(mask.sum())
        if self.n_tracked < self._cfg.min_inliers:
            self._prev_pts_world = pts_world
            self._prev_pose      = robot_pose.copy()
            return self.last_v, self.last_omega

        p_prev = pts_img_prev[:n_match][mask]
        p_curr = pts_img_curr[:n_match][mask]

        # Estimate planar homography → extract (v, ω)
        v_est, omega_est, inlier_ratio = self._estimate_motion(
            p_prev, p_curr, robot_pose, dt
        )

        self.inlier_ratio = inlier_ratio
        self.last_v       = v_est
        self.last_omega   = omega_est

        self._prev_pts_world = pts_world
        self._prev_pose      = robot_pose.copy()

        return v_est, omega_est

    # ── Frame generation (simulation) ────────────────────────────

    def _generate_frame(
        self, robot_pose: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Project world features into image coordinates with pixel noise.

        Returns
        -------
        pts_img   : (N, 2) noisy pixel coordinates for points in view
        pts_world : (N, 2) corresponding world-XY positions
        """
        wf = self._cfg.world_features
        if wf is None or len(wf) == 0:
            # Fallback: random features ahead of robot
            wf = self._random_features(robot_pose, n=self._cfg.n_features)

        pts_img_all = self._project(wf, robot_pose)
        mask        = self._in_image(pts_img_all)

        pts_img   = pts_img_all[mask]
        pts_world = wf[mask]

        # Add pixel noise
        noise    = self._rng.normal(0, self._cfg.pixel_noise, pts_img.shape)
        pts_img  = pts_img + noise

        return pts_img, pts_world

    def _random_features(
        self, robot_pose: np.ndarray, n: int = 60
    ) -> np.ndarray:
        """Generate random world features in a band ahead of the robot."""
        x, y, theta = robot_pose
        # Spread features ±10 m laterally, 2–20 m ahead
        r     = self._rng.uniform(2, 20, n)
        alpha = self._rng.uniform(-np.pi / 3, np.pi / 3, n)
        fx    = x + r * np.cos(theta + alpha)
        fy    = y + r * np.sin(theta + alpha)
        return np.column_stack([fx, fy])

    # ── Geometry helpers ─────────────────────────────────────────

    def _project(
        self, pts_world: np.ndarray, robot_pose: np.ndarray
    ) -> np.ndarray:
        """
        Project 2-D world points onto the image plane of a forward-facing,
        downward-tilted camera mounted at height h above the ground plane.

        World (2D) → camera (3D) via:
            Z_cam = h,   X_cam = dx·cos(θ) + dy·sin(θ),
            Y_cam = h  (constant for flat terrain)
        where (dx, dy) = (lx−x, ly−y) in world frame.

        Then standard pinhole:  u = fx * X / Z + cx, etc.
        """
        cfg = self._cfg
        x, y, theta = robot_pose

        dx = pts_world[:, 0] - x
        dy = pts_world[:, 1] - y

        # Rotate into robot body frame
        X_body = dx * np.cos(theta) + dy * np.sin(theta)
        Y_body = -dx * np.sin(theta) + dy * np.cos(theta)

        # Camera looks along +X_body; height gives the depth
        Z_cam = cfg.cam_height  # scalar (flat ground assumption)
        X_cam = X_body
        Y_cam = Y_body

        # Avoid division by near-zero depth
        behind = X_cam < 0.1
        X_cam  = np.where(behind, 0.1, X_cam)

        u = cfg.fx * (Y_cam / X_cam) + cfg.cx
        v = cfg.fy * (Z_cam / X_cam) + cfg.cy

        return np.column_stack([u, v])

    def _in_image(self, pts_img: np.ndarray) -> np.ndarray:
        """Boolean mask: True iff point falls inside the image frame."""
        cfg = self._cfg
        u, v = pts_img[:, 0], pts_img[:, 1]
        return (u >= 0) & (u < cfg.img_w) & (v >= 0) & (v < cfg.img_h)

    # ── Motion estimation ─────────────────────────────────────────

    def _estimate_motion(
        self,
        p_prev: np.ndarray,
        p_curr: np.ndarray,
        robot_pose: np.ndarray,
        dt: float,
    ) -> tuple[float, float, float]:
        """
        Recover (v, ω) from pixel correspondences via a planar homography.

        Steps
        -----
        1. Normalise image coordinates with K⁻¹.
        2. Compute homography H with RANSAC-style outlier rejection.
        3. Decompose H into rotation angle dθ and translation (tx, ty).
        4. Recover metric scale from the known camera height.
        5. Convert (dx, dy, dθ) to (v, ω) and inject calibration noise.

        Returns
        -------
        (v_est, omega_est, inlier_ratio)
        """
        cfg = self._cfg

        # ── 1. Normalise to metric camera coordinates ─────────────
        K_inv = np.array([
            [1.0 / cfg.fx, 0,            -cfg.cx / cfg.fx],
            [0,            1.0 / cfg.fy, -cfg.cy / cfg.fy],
            [0,            0,             1.0             ],
        ])
        def to_norm(pts):
            h = np.column_stack([pts, np.ones(len(pts))])
            return (K_inv @ h.T).T[:, :2]

        n_pts  = to_norm(p_prev)
        n_curr = to_norm(p_curr)

        # ── 2. Fit homography with RANSAC ─────────────────────────
        H, inlier_ratio = self._ransac_homography(n_pts, n_curr)

        if H is None:
            return self.last_v, self.last_omega, 0.0

        # ── 3. Decompose into rotation + translation ───────────────
        #   For a planar scene: H ≈ R + (1/d) t nᵀ
        #   We extract the in-plane rotation angle from H directly.
        dtheta  = np.arctan2(H[1, 0] - H[0, 1],
                             H[0, 0] + H[1, 1])
        tx_norm = H[0, 2]
        ty_norm = H[1, 2]

        # ── 4. Metric scale via camera height (ground-plane VO) ─────
        #   Z_cam = h, so metric displacement ≈ tx_norm * h
        scale = cfg.cam_height if cfg.use_ground_plane else 1.0
        dx_cam =  tx_norm * scale   # forward in camera / body X
        dy_cam =  ty_norm * scale   # lateral

        # distance travelled this frame
        dist = np.sqrt(dx_cam**2 + dy_cam**2)

        # sign: if flow is predominantly forward, v > 0
        v_raw     = np.sign(dx_cam) * dist / max(dt, 1e-6)
        omega_raw = wrap_angle(dtheta) / max(dt, 1e-6)

        # ── 5. Inject VO noise (calibration / model errors) ─────────
        v_est     = v_raw     + self._rng.normal(0, cfg.v_noise_std)
        omega_est = omega_raw + self._rng.normal(0, cfg.omega_noise_std)

        return float(v_est), float(omega_est), float(inlier_ratio)

    # ── RANSAC homography ─────────────────────────────────────────

    def _ransac_homography(
        self,
        pts1: np.ndarray,
        pts2: np.ndarray,
    ) -> tuple[np.ndarray | None, float]:
        """
        Minimal 4-point DLT homography with RANSAC outlier rejection.

        Returns (H, inlier_ratio).  H is None if fewer than min_inliers
        inliers are found.
        """
        cfg    = self._cfg
        n      = len(pts1)
        best_H = None
        best_n = 0
        best_inliers = np.zeros(n, dtype=bool)

        n_iter = 200
        for _ in range(n_iter):
            idx  = self._rng.choice(n, 4, replace=False)
            H_c  = self._dlt4(pts1[idx], pts2[idx])
            if H_c is None:
                continue
            inliers = self._count_inliers(H_c, pts1, pts2, cfg.ransac_thr)
            if inliers.sum() > best_n:
                best_n       = int(inliers.sum())
                best_H       = H_c
                best_inliers = inliers

        if best_n < cfg.min_inliers:
            return None, 0.0

        # Refit on all inliers
        H_final = self._dlt_full(pts1[best_inliers], pts2[best_inliers])
        inlier_ratio = best_n / n

        return H_final, inlier_ratio

    @staticmethod
    def _dlt4(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
        """Direct Linear Transform for 4-point homography (normalised coords)."""
        A = []
        for (x, y), (xp, yp) in zip(src, dst):
            A.append([-x, -y, -1,  0,  0,  0, xp*x, xp*y, xp])
            A.append([ 0,  0,  0, -x, -y, -1, yp*x, yp*y, yp])
        A  = np.array(A)
        _, _, Vt = np.linalg.svd(A)
        h  = Vt[-1]
        H  = h.reshape(3, 3)
        if abs(H[2, 2]) < 1e-10:
            return None
        return H / H[2, 2]

    @staticmethod
    def _dlt_full(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """Overdetermined DLT using all inlier correspondences."""
        A = []
        for (x, y), (xp, yp) in zip(src, dst):
            A.append([-x, -y, -1,  0,  0,  0, xp*x, xp*y, xp])
            A.append([ 0,  0,  0, -x, -y, -1, yp*x, yp*y, yp])
        A  = np.array(A)
        _, _, Vt = np.linalg.svd(A)
        h  = Vt[-1]
        H  = h.reshape(3, 3)
        if abs(H[2, 2]) < 1e-10:
            return H
        return H / H[2, 2]

    @staticmethod
    def _count_inliers(
        H: np.ndarray,
        pts1: np.ndarray,
        pts2: np.ndarray,
        thr: float,
    ) -> np.ndarray:
        """Symmetric transfer error < thr²  →  inlier."""
        n = len(pts1)
        p1h = np.column_stack([pts1, np.ones(n)])
        p2h = np.column_stack([pts2, np.ones(n)])

        proj12 = (H @ p1h.T).T
        proj12 /= proj12[:, 2:3] + 1e-12

        H_inv  = np.linalg.inv(H)
        proj21 = (H_inv @ p2h.T).T
        proj21 /= proj21[:, 2:3] + 1e-12

        err12 = np.sum((proj12[:, :2] - pts2)**2, axis=1)
        err21 = np.sum((proj21[:, :2] - pts1)**2, axis=1)

        return (err12 + err21) < (2 * thr**2)


# ─────────────────────────────────────────────────────────────────
# Factory helper
# ─────────────────────────────────────────────────────────────────

def build_visual_odometry(config: dict) -> VisualOdometry | None:
    """
    Construct a VisualOdometry instance from the full SLAM config dict.

    Returns None if visual_odometry is absent or disabled, so callers
    can do:  ``vo = build_visual_odometry(config)  # may be None``

    Example config/params.yaml snippet
    ────────────────────────────────────
    visual_odometry:
      enabled: true
      fx: 320.0
      fy: 320.0
      cx: 320.0
      cy: 240.0
      img_width:  640
      img_height: 480
      camera_height_m: 1.5
      n_features: 80
      pixel_noise_std: 0.5
      ransac_threshold_px: 2.0
      min_inliers: 12
      use_ground_plane: true
      v_noise_std:     0.05
      omega_noise_std: 0.02
      weight: 0.5          # blend: u_fused = weight*u_vo + (1-weight)*u_odo
    """
    vo_cfg_raw = config.get("visual_odometry", {})
    if not vo_cfg_raw.get("enabled", False):
        return None
    return VisualOdometry(VOConfig(vo_cfg_raw))


# ─────────────────────────────────────────────────────────────────
# Mode-dispatching factory (replaces the original build_visual_odometry
# defined above — kept for backward compatibility via the name below)
# ─────────────────────────────────────────────────────────────────

def build_visual_odometry(config: dict):  # noqa: F811  (intentional redefinition)
    """
    Dispatch to synthetic or real-image VO based on
    visual_odometry.mode ("synthetic" | "real").

    Returns None when the section is absent or enabled: false.
    """
    vo_cfg_raw = config.get("visual_odometry", {})
    if not vo_cfg_raw.get("enabled", False):
        return None

    if vo_cfg_raw.get("mode", "synthetic") == "real":
        from slam.image_vo import build_real_image_vo
        return build_real_image_vo(config)

    return VisualOdometry(VOConfig(vo_cfg_raw))
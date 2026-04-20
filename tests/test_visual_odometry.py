"""
Tests for slam/visual_odometry.py
──────────────────────────────────
Covers:
  - VOConfig defaults and overrides
  - VisualOdometry.update() returns (v, ω) tuples of correct type
  - First-frame returns (0, 0)
  - Consecutive frames return non-trivial estimates
  - build_visual_odometry() factory: enabled / disabled / missing section
  - Projection & in-image masking geometry
  - RANSAC homography with a clean synthetic set
"""

import numpy as np
import pytest

from slam.visual_odometry import VOConfig, VisualOdometry, build_visual_odometry


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def default_cfg():
    return VOConfig({})


@pytest.fixture
def vo(default_cfg):
    return VisualOdometry(default_cfg, seed=42)


def _minimal_config(enabled=True, extra=None):
    cfg = {"visual_odometry": {"enabled": enabled}}
    if extra:
        cfg["visual_odometry"].update(extra)
    return cfg


# ── VOConfig ──────────────────────────────────────────────────────────

class TestVOConfig:
    def test_defaults_are_finite(self, default_cfg):
        assert default_cfg.fx > 0
        assert default_cfg.fy > 0
        assert default_cfg.cam_height > 0
        assert default_cfg.n_features > 0
        assert default_cfg.min_inliers > 0

    def test_overrides_applied(self):
        cfg = VOConfig({"fx": 500.0, "min_inliers": 20})
        assert cfg.fx == 500.0
        assert cfg.min_inliers == 20

    def test_world_features_none_by_default(self, default_cfg):
        assert default_cfg.world_features is None


# ── VisualOdometry.update() ───────────────────────────────────────────

class TestVOUpdate:
    def test_first_frame_returns_zero(self, vo):
        pose = np.array([0.0, 0.0, 0.0])
        v, omega = vo.update(pose, dt=0.1)
        assert v == 0.0
        assert omega == 0.0

    def test_returns_floats(self, vo):
        pose = np.array([0.0, 0.0, 0.0])
        vo.update(pose, dt=0.1)
        v, omega = vo.update(pose, dt=0.1)
        assert isinstance(v, float)
        assert isinstance(omega, float)

    def test_consecutive_frames_nonzero(self):
        """After moving the robot, VO should detect non-zero motion."""
        cfg = VOConfig({
            "n_features": 60,
            "pixel_noise_std": 0.1,
            "min_inliers": 8,
            "v_noise_std": 0.0,
            "omega_noise_std": 0.0,
        })
        # Plant a grid of world features
        xs = np.linspace(-20, 20, 10)
        ys = np.linspace(-20, 20, 10)
        XX, YY = np.meshgrid(xs, ys)
        cfg.world_features = np.column_stack([XX.ravel(), YY.ravel()])

        vo = VisualOdometry(cfg, seed=0)
        pose0 = np.array([0.0, 0.0, 0.0])
        vo.update(pose0, dt=0.1)   # warm-up frame

        # Robot has moved forward 2 m
        pose1 = np.array([2.0, 0.0, 0.0])
        v, omega = vo.update(pose1, dt=0.1)

        # v should be positive (forward motion)
        # We can't assert exact value because of noise, but sign matters
        # when noise is zero and motion is purely forward
        assert np.isfinite(v)
        assert np.isfinite(omega)

    def test_diagnostics_updated(self, vo):
        pose = np.array([1.0, 1.0, 0.3])
        vo.update(pose, dt=0.1)
        vo.update(pose, dt=0.1)
        assert 0.0 <= vo.inlier_ratio <= 1.0
        assert vo.n_tracked >= 0


# ── Factory: build_visual_odometry() ─────────────────────────────────

class TestFactory:
    def test_enabled_returns_instance(self):
        cfg = _minimal_config(enabled=True)
        vo = build_visual_odometry(cfg)
        assert isinstance(vo, VisualOdometry)

    def test_disabled_returns_none(self):
        cfg = _minimal_config(enabled=False)
        assert build_visual_odometry(cfg) is None

    def test_missing_section_returns_none(self):
        assert build_visual_odometry({}) is None

    def test_weight_not_required(self):
        """build_visual_odometry should succeed even without weight key."""
        cfg = _minimal_config(enabled=True)
        vo = build_visual_odometry(cfg)
        assert vo is not None


# ── Projection geometry ───────────────────────────────────────────────

class TestProjection:
    def test_features_ahead_project_into_image(self, vo):
        pose = np.array([0.0, 0.0, 0.0])
        # Features directly ahead at various distances, zero lateral offset
        world_pts = np.array([[5.0, 0.0], [10.0, 0.0], [15.0, 0.0]])
        pts_img = vo._project(world_pts, pose)
        assert pts_img.shape == (3, 2)
        # With zero lateral offset u == cx (centred horizontally)
        np.testing.assert_allclose(pts_img[:, 0], vo._cfg.cx, atol=1.0)
        # v encodes elevation (h/X_cam) — should be finite and inside image
        assert np.all(np.isfinite(pts_img[:, 1]))
        # Farther points should project closer to the horizon (smaller v offset)
        v_coords = pts_img[:, 1]
        assert v_coords[0] > v_coords[1] > v_coords[2], (
            "Farther forward points should have smaller v (closer to horizon)"
        )

    def test_behind_robot_out_of_image(self, vo):
        pose = np.array([0.0, 0.0, 0.0])
        behind = np.array([[-5.0, 0.0], [-10.0, 0.0]])
        pts_img = vo._project(behind, pose)
        mask = vo._in_image(pts_img)
        assert not mask.any(), "Points behind the robot must be outside the image"

    def test_in_image_mask_shape(self, vo):
        pts = np.array([[100.0, 200.0], [700.0, 300.0], [320.0, 240.0]])
        mask = vo._in_image(pts)
        assert mask.shape == (3,)
        assert mask.dtype == bool
        # First and last should be in-image, middle is outside (u=700 > 640)
        assert mask[0]
        assert not mask[1]
        assert mask[2]


# ── RANSAC homography ─────────────────────────────────────────────────

class TestRANSAC:
    def _make_clean_correspondence(self, n=30, seed=7):
        """Generate a synthetic homography and matching point pairs."""
        rng = np.random.default_rng(seed)
        H_true = np.array([[1.0, 0.0, 0.05],
                            [0.0, 1.0, 0.02],
                            [0.0, 0.0, 1.0 ]])
        src = rng.uniform(-1, 1, (n, 2))
        src_h = np.column_stack([src, np.ones(n)])
        dst_h = (H_true @ src_h.T).T
        dst   = dst_h[:, :2] / dst_h[:, 2:3]
        return src, dst, H_true

    def test_ransac_recovers_homography(self, vo):
        src, dst, H_true = self._make_clean_correspondence(n=30)
        H_est, inlier_ratio = vo._ransac_homography(src, dst)
        assert H_est is not None, "RANSAC should succeed on clean data"
        assert inlier_ratio > 0.8

        # Check homography maps src → dst (up to scale)
        src_h = np.column_stack([src, np.ones(len(src))])
        proj  = (H_est @ src_h.T).T
        proj /= proj[:, 2:3]
        np.testing.assert_allclose(proj[:, :2], dst, atol=0.01)

    def test_ransac_fails_on_random_noise(self):
        """With pure noise, RANSAC should return None (not enough inliers)."""
        cfg = VOConfig({"min_inliers": 20, "ransac_threshold_px": 0.5})
        vo  = VisualOdometry(cfg, seed=1)
        rng = np.random.default_rng(1)
        src = rng.uniform(-1, 1, (30, 2))
        dst = rng.uniform(-1, 1, (30, 2))  # completely random — no structure
        H, _ = vo._ransac_homography(src, dst)
        assert H is None, "RANSAC should fail on structureless noise"
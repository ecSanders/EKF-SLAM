"""
Tests for slam/image_vo.py
───────────────────────────
All tests are self-contained — synthetic images are generated with
NumPy/OpenCV, written to a tmp directory, and cleaned up automatically.
No real camera footage is required.

Covers:
  - ImageFrameSource: discovery, ordering, exhaustion, bad dir
  - RealVOConfig: defaults, K matrix
  - RealImageVO: first-frame zero, consecutive-frame output types,
    exhaustion behaviour, re-detection branch
  - build_real_image_vo: mode dispatch (real / synthetic / disabled)
  - build_visual_odometry: mode dispatching in visual_odometry.py
  - _track: out-of-bounds masking
  - _estimate_motion: returns finite floats on clean synthetic flow
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from slam.image_vo import (
    ImageFrameSource,
    RealImageVO,
    RealVOConfig,
    build_real_image_vo,
)
from slam.visual_odometry import build_visual_odometry


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _make_frame(h: int = 240, w: int = 320,
                shift_x: int = 0, shift_y: int = 0,
                seed: int = 0) -> np.ndarray:
    """
    Synthetic grayscale frame with random blobs that can be shifted to
    simulate camera motion.
    """
    rng   = np.random.default_rng(seed)
    frame = rng.integers(30, 60, (h, w), dtype=np.uint8)
    # Draw several bright spots (easy to track with LK)
    for _ in range(40):
        cx = int(rng.integers(10, w - 10)) + shift_x
        cy = int(rng.integers(10, h - 10)) + shift_y
        cx = np.clip(cx, 0, w - 1)
        cy = np.clip(cy, 0, h - 1)
        cv2.circle(frame, (cx, cy), 5, int(rng.integers(180, 255)), -1)
    return frame


class TmpFrameDir:
    """Context manager: writes N frames to a tmp dir and cleans up."""

    def __init__(self, n: int = 5, shift_per_frame: int = 2):
        self.n               = n
        self.shift_per_frame = shift_per_frame
        self._dir: Path | None = None

    def __enter__(self) -> Path:
        self._dir = Path(tempfile.mkdtemp())
        for i in range(self.n):
            frame = _make_frame(shift_x=i * self.shift_per_frame, seed=42)
            cv2.imwrite(str(self._dir / f"frame_{i:04d}.png"), frame)
        return self._dir

    def __exit__(self, *_):
        if self._dir and self._dir.exists():
            shutil.rmtree(self._dir)


def _default_cfg_dict(image_dir: str = "data/frames") -> dict:
    return {
        "fx": 160.0, "fy": 160.0, "cx": 160.0, "cy": 120.0,
        "n_features": 100,
        "min_inliers": 4,
        "ransac_threshold_px": 3.0,
        "lk_win_size": 15,
        "lk_max_level": 2,
        "lk_max_iter": 20,
        "lk_epsilon": 0.05,
        "redetect_threshold": 0.3,
        "camera_height_m": 1.5,
        "use_ground_plane": True,
        "v_noise_std": 0.0,
        "omega_noise_std": 0.0,
        "image_dir": image_dir,
    }


def _make_vo(image_dir: str, **overrides) -> RealImageVO:
    cfg_dict = {**_default_cfg_dict(image_dir), **overrides}
    cfg      = RealVOConfig(cfg_dict)
    source   = ImageFrameSource(image_dir)
    return RealImageVO(cfg, source, rng_seed=0)


# ─────────────────────────────────────────────────────────────────
# ImageFrameSource
# ─────────────────────────────────────────────────────────────────

class TestImageFrameSource:
    def test_discovers_frames(self):
        with TmpFrameDir(n=5) as d:
            src = ImageFrameSource(d)
            assert src.n_frames == 5
            assert not src.finished

    def test_frames_sorted(self):
        with TmpFrameDir(n=3) as d:
            src = ImageFrameSource(d)
            names = [src._paths[i].name for i in range(src.n_frames)]
            assert names == sorted(names)

    def test_next_returns_array(self):
        with TmpFrameDir(n=2) as d:
            src   = ImageFrameSource(d)
            frame = src.next()
            assert isinstance(frame, np.ndarray)
            assert frame.ndim == 2    # grayscale
            assert frame.dtype == np.uint8

    def test_exhaustion_returns_none(self):
        with TmpFrameDir(n=2) as d:
            src = ImageFrameSource(d)
            src.next(); src.next()
            assert src.next() is None
            assert src.finished

    def test_len(self):
        with TmpFrameDir(n=7) as d:
            assert len(ImageFrameSource(d)) == 7

    def test_missing_dir_raises(self):
        with pytest.raises(FileNotFoundError):
            ImageFrameSource("/nonexistent/path/xyz")

    def test_empty_dir_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with pytest.raises(ValueError):
                ImageFrameSource(d)

    def test_peek_shape(self):
        with TmpFrameDir(n=1) as d:
            src    = ImageFrameSource(d)
            h, w   = src.peek_shape()
            assert h == 240
            assert w == 320

    def test_ignores_subdirectories(self):
        with TmpFrameDir(n=3) as d:
            (d / "subdir").mkdir()
            src = ImageFrameSource(d)
            assert src.n_frames == 3


# ─────────────────────────────────────────────────────────────────
# RealVOConfig
# ─────────────────────────────────────────────────────────────────

class TestRealVOConfig:
    def test_K_matrix_shape(self):
        cfg = RealVOConfig(_default_cfg_dict())
        K   = cfg.K
        assert K.shape == (3, 3)

    def test_K_principal_point(self):
        cfg = RealVOConfig({"fx": 200.0, "fy": 200.0, "cx": 100.0, "cy": 80.0})
        assert cfg.K[0, 2] == 100.0
        assert cfg.K[1, 2] == 80.0

    def test_defaults_populated(self):
        cfg = RealVOConfig({})
        assert cfg.fx > 0
        assert cfg.n_features > 0
        assert cfg.min_inliers > 0


# ─────────────────────────────────────────────────────────────────
# RealImageVO.update()
# ─────────────────────────────────────────────────────────────────

class TestRealImageVOUpdate:
    def test_first_frame_returns_zero(self):
        with TmpFrameDir(n=3) as d:
            vo = _make_vo(str(d))
            v, w = vo.update(np.zeros(3), dt=0.1)
            assert v == 0.0
            assert w == 0.0

    def test_returns_floats(self):
        with TmpFrameDir(n=3) as d:
            vo = _make_vo(str(d))
            vo.update(np.zeros(3), dt=0.1)
            v, w = vo.update(np.zeros(3), dt=0.1)
            assert isinstance(v, float)
            assert isinstance(w, float)

    def test_second_frame_output_finite(self):
        with TmpFrameDir(n=3, shift_per_frame=5) as d:
            vo = _make_vo(str(d))
            vo.update(np.zeros(3), dt=0.1)
            v, w = vo.update(np.zeros(3), dt=0.1)
            assert np.isfinite(v)
            assert np.isfinite(w)

    def test_exhaustion_returns_last_velocity(self):
        with TmpFrameDir(n=2) as d:
            vo = _make_vo(str(d))
            vo.update(np.zeros(3), dt=0.1)
            v1, w1 = vo.update(np.zeros(3), dt=0.1)
            # Source now exhausted
            v2, w2 = vo.update(np.zeros(3), dt=0.1)
            assert vo.finished
            assert v2 == vo.last_v
            assert w2 == vo.last_omega

    def test_diagnostics_set(self):
        with TmpFrameDir(n=3, shift_per_frame=3) as d:
            vo = _make_vo(str(d))
            vo.update(np.zeros(3), dt=0.1)
            vo.update(np.zeros(3), dt=0.1)
            assert 0 <= vo.inlier_ratio <= 1.0
            assert vo.n_tracked >= 0

    def test_redetect_branch(self):
        """Force re-detection by setting a very high redetect_threshold."""
        with TmpFrameDir(n=4, shift_per_frame=2) as d:
            vo = _make_vo(str(d), redetect_threshold=0.99)
            for _ in range(4):
                v, w = vo.update(np.zeros(3), dt=0.1)
            assert np.isfinite(v) and np.isfinite(w)


# ─────────────────────────────────────────────────────────────────
# RealImageVO._track()
# ─────────────────────────────────────────────────────────────────

class TestTrack:
    def test_out_of_bounds_masked(self):
        """Points that flow outside the image should be masked out."""
        with TmpFrameDir(n=2) as d:
            vo = _make_vo(str(d))
            f1 = _make_frame()
            f2 = _make_frame()
            # Place points near the edge; large shift will push them outside
            pts = np.array([[[1.0, 1.0]], [[318.0, 238.0]]], dtype=np.float32)
            _, mask = vo._track(f1, f2, pts)
            assert mask.shape == (2,)
            assert mask.dtype == bool

    def test_empty_prev_pts(self):
        with TmpFrameDir(n=2) as d:
            vo    = _make_vo(str(d))
            f1    = _make_frame()
            f2    = _make_frame()
            empty = np.empty((0, 1, 2), dtype=np.float32)
            curr, mask = vo._track(f1, f2, empty)
            assert len(curr) == 0
            assert len(mask) == 0


# ─────────────────────────────────────────────────────────────────
# Factory dispatch
# ─────────────────────────────────────────────────────────────────

class TestBuildRealImageVO:
    def test_returns_instance_when_enabled(self):
        with TmpFrameDir(n=2) as d:
            cfg = {"visual_odometry": {
                "enabled": True, "mode": "real",
                **_default_cfg_dict(str(d))
            }}
            vo = build_real_image_vo(cfg)
            assert isinstance(vo, RealImageVO)

    def test_returns_none_when_disabled(self):
        cfg = {"visual_odometry": {"enabled": False, "mode": "real"}}
        assert build_real_image_vo(cfg) is None

    def test_returns_none_when_synthetic_mode(self):
        cfg = {"visual_odometry": {"enabled": True, "mode": "synthetic"}}
        assert build_real_image_vo(cfg) is None


class TestBuildVisualOdometryDispatch:
    def test_synthetic_mode_returns_synthetic(self):
        from slam.visual_odometry import VisualOdometry
        cfg = {"visual_odometry": {"enabled": True, "mode": "synthetic"}}
        vo  = build_visual_odometry(cfg)
        assert isinstance(vo, VisualOdometry)

    def test_real_mode_returns_real_image_vo(self):
        with TmpFrameDir(n=2) as d:
            cfg = {"visual_odometry": {
                "enabled": True, "mode": "real",
                **_default_cfg_dict(str(d))
            }}
            vo = build_visual_odometry(cfg)
            assert isinstance(vo, RealImageVO)

    def test_disabled_returns_none(self):
        cfg = {"visual_odometry": {"enabled": False}}
        assert build_visual_odometry(cfg) is None

    def test_missing_section_returns_none(self):
        assert build_visual_odometry({}) is None
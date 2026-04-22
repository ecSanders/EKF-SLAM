"""
Tests for data/loader.py — TUMRGBDLoader
─────────────────────────────────────────
All tests generate synthetic on-disk fixtures (tmp dirs) so no real
dataset download is required.

Covers:
  - Auto-detection of both image layouts (images/ and rgb/ + rgb.txt)
  - Groundtruth parsing: comments, 8-column format, quaternion→yaw
  - Timestamp association: nearest-neighbour match, 50 ms tolerance
  - Iteration: correct (v, ω, dt) from finite-difference of GT poses
  - subsample and max_dt config options
  - Error handling: missing dir, missing GT, no images, no GT overlap
  - load_groundtruth() shape and content
  - get_loader() dispatch for "tum_rgbd"
"""

from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from data.loader import TUMRGBDLoader, _quat_to_yaw, _wrap, get_loader


# ─────────────────────────────────────────────────────────────────
# Fixture helpers
# ─────────────────────────────────────────────────────────────────

BASE_TS   = 1305031102.0          # arbitrary base Unix timestamp
FRAME_DT  = 1.0 / 30.0           # ~33 ms between frames


def _black_image(path: Path, h: int = 60, w: int = 80) -> None:
    cv2.imwrite(str(path), np.zeros((h, w), dtype=np.uint8))


def _write_groundtruth(path: Path, entries: list[tuple]) -> None:
    """entries: list of (timestamp, tx, ty, tz, qx, qy, qz, qw)"""
    with open(path, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for e in entries:
            f.write(" ".join(str(v) for v in e) + "\n")


def _identity_quat():
    """Quaternion for zero rotation (identity)."""
    return (0.0, 0.0, 0.0, 1.0)   # qx qy qz qw


def _yaw_quat(yaw: float):
    """Quaternion for a pure Z-rotation of `yaw` radians."""
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


class TmpTUMDir:
    """
    Context manager that builds a minimal TUM sequence on disk.

    Parameters
    ----------
    n           : number of frames
    layout      : "mrpt"     → images/  (MRPT mirror format)
                  "official" → rgb/ + rgb.txt  (official TUM format)
    poses       : list of (x, y, yaw) per frame; defaults to straight-line
    frame_dt    : seconds between frames
    gt_offset   : shift GT timestamps by this many seconds (for mismatch tests)
    """

    def __init__(self, n: int = 5, layout: str = "mrpt",
                 poses: list | None = None,
                 frame_dt: float = FRAME_DT,
                 gt_offset: float = 0.0):
        self.n         = n
        self.layout    = layout
        self.frame_dt  = frame_dt
        self.gt_offset = gt_offset
        self.poses     = poses or [(float(i) * frame_dt * 1.0, 0.0, 0.0)
                                   for i in range(n)]
        self._dir: Path | None = None

    def __enter__(self) -> Path:
        self._dir = Path(tempfile.mkdtemp())
        timestamps = [BASE_TS + i * self.frame_dt for i in range(self.n)]

        # ── Images ────────────────────────────────────────────────
        if self.layout == "mrpt":
            img_dir = self._dir / "images"
            img_dir.mkdir()
            for ts in timestamps:
                _black_image(img_dir / f"{ts:.6f}_rgb.png")
        else:  # official
            img_dir = self._dir / "rgb"
            img_dir.mkdir()
            with open(self._dir / "rgb.txt", "w") as f:
                f.write("# timestamp filename\n")
                for ts in timestamps:
                    fname = f"{ts:.6f}.png"
                    _black_image(img_dir / fname)
                    f.write(f"{ts:.6f} rgb/{fname}\n")

        # ── Groundtruth ───────────────────────────────────────────
        gt_entries = []
        for i, ts in enumerate(timestamps):
            x, y, yaw = self.poses[i] if i < len(self.poses) else (0.0, 0.0, 0.0)
            qx, qy, qz, qw = _yaw_quat(yaw)
            gt_entries.append((ts + self.gt_offset, x, y, 1.6, qx, qy, qz, qw))
        _write_groundtruth(self._dir / "groundtruth.txt", gt_entries)

        return self._dir

    def __exit__(self, *_):
        if self._dir and self._dir.exists():
            shutil.rmtree(self._dir)


def _make_loader(tmpdir: Path, **overrides) -> TUMRGBDLoader:
    cfg = {"dataset": {"name": "tum_rgbd", "path": str(tmpdir)},
           "motion": {"dt": FRAME_DT}}
    cfg["dataset"].update(overrides)
    return TUMRGBDLoader(cfg)


# ─────────────────────────────────────────────────────────────────
# _quat_to_yaw helper
# ─────────────────────────────────────────────────────────────────

class TestQuatToYaw:
    def test_identity_is_zero(self):
        assert abs(_quat_to_yaw(0, 0, 0, 1)) < 1e-9

    def test_90_degree_yaw(self):
        qx, qy, qz, qw = _yaw_quat(math.pi / 2)
        yaw = _quat_to_yaw(qx, qy, qz, qw)
        assert abs(yaw - math.pi / 2) < 1e-6

    def test_negative_yaw(self):
        qx, qy, qz, qw = _yaw_quat(-math.pi / 4)
        yaw = _quat_to_yaw(qx, qy, qz, qw)
        assert abs(yaw + math.pi / 4) < 1e-6

    def test_180_degree_yaw(self):
        qx, qy, qz, qw = _yaw_quat(math.pi)
        yaw = _quat_to_yaw(qx, qy, qz, qw)
        assert abs(abs(yaw) - math.pi) < 1e-6


# ─────────────────────────────────────────────────────────────────
# Layout auto-detection
# ─────────────────────────────────────────────────────────────────

class TestLayoutDetection:
    def test_mrpt_layout_detected(self):
        with TmpTUMDir(n=3, layout="mrpt") as d:
            loader = _make_loader(d)
            assert "images" in str(loader.image_dir)
            assert loader.n_frames == 3

    def test_official_layout_detected(self):
        with TmpTUMDir(n=3, layout="official") as d:
            loader = _make_loader(d)
            assert "rgb" in str(loader.image_dir)
            assert loader.n_frames == 3

    def test_image_subdir_override(self):
        with TmpTUMDir(n=2, layout="mrpt") as d:
            loader = _make_loader(d, image_subdir="images")
            assert loader.n_frames == 2

    def test_missing_dir_raises(self):
        with pytest.raises(FileNotFoundError):
            _make_loader(Path("/nonexistent/path/xyz"))

    def test_missing_groundtruth_raises(self):
        with TmpTUMDir(n=2) as d:
            (d / "groundtruth.txt").unlink()
            with pytest.raises(FileNotFoundError):
                _make_loader(d)


# ─────────────────────────────────────────────────────────────────
# Groundtruth parsing
# ─────────────────────────────────────────────────────────────────

class TestGroundtruthParsing:
    def test_comment_lines_skipped(self):
        with TmpTUMDir(n=3) as d:
            # Prepend extra comment lines
            content = (d / "groundtruth.txt").read_text()
            (d / "groundtruth.txt").write_text("# extra comment\n" + content)
            loader = _make_loader(d)
            assert loader.n_frames == 3

    def test_yaw_extracted_from_gt(self):
        """90-degree yaw should appear as ~π/2 in the frame list."""
        yaw = math.pi / 2
        poses = [(0.0, 0.0, yaw)] * 3
        with TmpTUMDir(n=3, poses=poses) as d:
            loader = _make_loader(d)
            _, _, x, y, theta = loader._frames[0]
            assert abs(theta - yaw) < 1e-4


# ─────────────────────────────────────────────────────────────────
# Timestamp association
# ─────────────────────────────────────────────────────────────────

class TestTimestampAssociation:
    def test_exact_match(self):
        with TmpTUMDir(n=4) as d:
            loader = _make_loader(d)
            assert loader.n_frames == 4

    def test_gt_outside_50ms_dropped(self):
        """Frames whose nearest GT entry is > 50 ms away → ValueError on init."""
        with TmpTUMDir(n=3, gt_offset=1.0) as d:   # GT shifted 1 s away
            with pytest.raises(ValueError, match="No frames could be matched"):
                _make_loader(d)

    def test_gt_within_50ms_kept(self):
        with TmpTUMDir(n=3, gt_offset=0.02) as d:  # 20 ms offset — within tolerance
            loader = _make_loader(d)
            assert loader.n_frames == 3


# ─────────────────────────────────────────────────────────────────
# Iteration / velocity estimation
# ─────────────────────────────────────────────────────────────────

class TestIteration:
    def test_yields_correct_number_of_steps(self):
        with TmpTUMDir(n=5) as d:
            steps = list(_make_loader(d))
            assert len(steps) == 5

    def test_first_step_u_zero(self):
        with TmpTUMDir(n=3) as d:
            step, u, obs, dt = next(iter(_make_loader(d)))
            assert step == 0
            np.testing.assert_array_equal(u, [0.0, 0.0])

    def test_observations_always_empty(self):
        """TUM has no LIDAR — observations should always be []."""
        with TmpTUMDir(n=3) as d:
            for _, _, obs, _ in _make_loader(d):
                assert obs == []

    def test_dt_matches_frame_rate(self):
        with TmpTUMDir(n=3) as d:
            steps = list(_make_loader(d))
            # Steps 1+ should have dt ≈ FRAME_DT
            for _, _, _, dt in steps[1:]:
                assert abs(dt - FRAME_DT) < 1e-3

    def test_forward_motion_gives_positive_v(self):
        """Robot moving in +X direction → v > 0."""
        poses = [(float(i) * 0.1, 0.0, 0.0) for i in range(5)]
        with TmpTUMDir(n=5, poses=poses) as d:
            results = list(_make_loader(d))
        for _, u, _, _ in results[1:]:
            assert u[0] > 0, f"Expected positive v, got {u[0]}"

    def test_turning_gives_nonzero_omega(self):
        """Robot rotating in yaw → ω ≠ 0."""
        poses = [(0.0, 0.0, float(i) * 0.1) for i in range(5)]
        with TmpTUMDir(n=5, poses=poses) as d:
            results = list(_make_loader(d))
        omegas = [u[1] for _, u, _, _ in results[1:]]
        assert any(abs(w) > 1e-3 for w in omegas)

    def test_u_values_are_finite(self):
        poses = [(float(i) * 0.05, float(i) * 0.02, float(i) * 0.01)
                 for i in range(6)]
        with TmpTUMDir(n=6, poses=poses) as d:
            for _, u, _, dt in _make_loader(d):
                assert np.all(np.isfinite(u))
                assert np.isfinite(dt)


# ─────────────────────────────────────────────────────────────────
# subsample and max_dt
# ─────────────────────────────────────────────────────────────────

class TestConfigOptions:
    def test_subsample_2_halves_steps(self):
        with TmpTUMDir(n=6) as d:
            steps = list(_make_loader(d, subsample=2))
            assert len(steps) == 3

    def test_subsample_1_uses_all(self):
        with TmpTUMDir(n=5) as d:
            steps = list(_make_loader(d, subsample=1))
            assert len(steps) == 5

    def test_max_dt_drops_large_gaps(self):
        """Frames with dt > max_dt should be skipped."""
        # Create 4 frames; insert a 2-second gap between frames 2 and 3
        ts0 = BASE_TS
        timestamps = [ts0, ts0 + FRAME_DT, ts0 + FRAME_DT + 2.0,
                      ts0 + FRAME_DT + 2.0 + FRAME_DT]
        tmp = Path(tempfile.mkdtemp())
        try:
            img_dir = tmp / "images"
            img_dir.mkdir()
            gt_entries = []
            for ts in timestamps:
                _black_image(img_dir / f"{ts:.6f}_rgb.png")
                gt_entries.append((ts, 0.0, 0.0, 1.6, 0.0, 0.0, 0.0, 1.0))
            _write_groundtruth(tmp / "groundtruth.txt", gt_entries)

            cfg = {"dataset": {"name": "tum_rgbd", "path": str(tmp),
                               "max_dt": 0.1}}
            loader  = TUMRGBDLoader(cfg)
            results = list(loader)
            # The large-gap step should be skipped
            dts = [dt for _, _, _, dt in results]
            assert all(d <= 0.1 + 1e-6 for d in dts)
        finally:
            shutil.rmtree(tmp)


# ─────────────────────────────────────────────────────────────────
# load_groundtruth()
# ─────────────────────────────────────────────────────────────────

class TestLoadGroundtruth:
    def test_shape(self):
        with TmpTUMDir(n=4) as d:
            gt = _make_loader(d).load_groundtruth()
            assert gt.shape == (4, 2)

    def test_x_y_values_correct(self):
        poses = [(1.0, 2.0, 0.0), (3.0, 4.0, 0.0), (5.0, 6.0, 0.0)]
        with TmpTUMDir(n=3, poses=poses) as d:
            gt = _make_loader(d).load_groundtruth()
            np.testing.assert_allclose(gt[:, 0], [1.0, 3.0, 5.0], atol=1e-4)
            np.testing.assert_allclose(gt[:, 1], [2.0, 4.0, 6.0], atol=1e-4)


# ─────────────────────────────────────────────────────────────────
# get_loader() dispatch
# ─────────────────────────────────────────────────────────────────

class TestGetLoaderDispatch:
    def test_tum_rgbd_dispatches_correctly(self):
        with TmpTUMDir(n=2) as d:
            cfg = {"dataset": {"name": "tum_rgbd", "path": str(d)}}
            loader = get_loader(cfg)
            assert isinstance(loader, TUMRGBDLoader)

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            get_loader({"dataset": {"name": "unknown_xyz"}})
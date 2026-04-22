"""
Tests for slam/loop_closure.py
────────────────────────────────
Covers:
  - LoopClosureConfig defaults and overrides
  - build_loop_closure() factory: enabled / disabled / missing section
  - _candidate_poses(): returns only well-separated close poses
  - _verify_landmark_overlap(): geometric visibility filter
  - _apply_correction(): EKF update reduces covariance trace
  - check(): full pipeline — cooldown, max_closures, actual detection
"""

import numpy as np
import pytest

from slam.loop_closure import (
    LoopClosureConfig,
    LoopClosureDetector,
    build_loop_closure,
)


# ── Helpers ───────────────────────────────────────────────────────────

class FakeSLAM:
    """Minimal stand-in for EKFSLAM to test loop closure in isolation."""

    def __init__(self, pose, landmarks: dict | None = None):
        n_lm = len(landmarks) if landmarks else 0
        n    = 3 + 2 * n_lm
        self._mu    = np.zeros(n)
        self._mu[:3] = pose
        self._Sigma  = np.eye(n) * 1.0

        # Fill in landmark positions
        self._landmarks: dict[int, int] = {}
        if landmarks:
            for i, (lm_id, xy) in enumerate(landmarks.items()):
                idx = 3 + 2 * i
                self._mu[idx]     = xy[0]
                self._mu[idx + 1] = xy[1]
                self._landmarks[lm_id] = idx

        self.pose_history: list[np.ndarray] = []

    @property
    def robot_pose(self) -> np.ndarray:
        return self._mu[:3].copy()

    @property
    def state_size(self) -> int:
        return len(self._mu)

    @property
    def landmark_positions(self) -> dict[int, np.ndarray]:
        return {lid: self._mu[idx:idx+2].copy()
                for lid, idx in self._landmarks.items()}


def _default_cfg(**overrides) -> LoopClosureConfig:
    base = {
        "detection_radius": 3.0,
        "min_separation_steps": 5,
        "min_landmark_overlap": 0.4,
        "min_shared_landmarks": 2,
        "cooldown_steps": 3,
        "correction_range_std": 0.5,
        "correction_bearing_std": 0.05,
        "correction_heading_std": 0.05,
        "max_closures": 0,
        "sensor_range": 50.0,
    }
    base.update(overrides)
    return LoopClosureConfig(base)


def _detector(**overrides) -> LoopClosureDetector:
    return LoopClosureDetector(_default_cfg(**overrides))


# ── LoopClosureConfig ─────────────────────────────────────────────────

class TestLoopClosureConfig:
    def test_defaults(self):
        cfg = LoopClosureConfig({})
        assert cfg.detection_radius > 0
        assert cfg.min_separation_steps > 0
        assert 0 < cfg.min_landmark_overlap <= 1
        assert cfg.cooldown_steps >= 0

    def test_overrides(self):
        cfg = LoopClosureConfig({"detection_radius": 7.5, "cooldown_steps": 100})
        assert cfg.detection_radius == 7.5
        assert cfg.cooldown_steps == 100


# ── Factory ───────────────────────────────────────────────────────────

class TestFactory:
    def test_enabled(self):
        cfg = {"loop_closure": {"enabled": True}}
        det = build_loop_closure(cfg)
        assert isinstance(det, LoopClosureDetector)

    def test_disabled(self):
        cfg = {"loop_closure": {"enabled": False}}
        assert build_loop_closure(cfg) is None

    def test_missing_section(self):
        assert build_loop_closure({}) is None


# ── _candidate_poses ─────────────────────────────────────────────────

class TestCandidatePoses:
    def _history(self, poses):
        return [np.array(p) for p in poses]

    def test_empty_when_not_enough_history(self):
        det  = _detector(min_separation_steps=10)
        cfg  = det._cfg
        hist = self._history([[0.0, 0.0, 0.0]] * 5)
        cur  = np.array([0.0, 0.0, 0.0])
        assert det._candidate_poses(hist, cur, 5, cfg) == []

    def test_nearby_past_pose_returned(self):
        det = _detector(detection_radius=5.0, min_separation_steps=5)
        cfg = det._cfg
        # Past pose at origin; current pose also near origin
        hist = self._history([[0.0, 0.0, 0.0]] * 20)
        cur  = np.array([1.0, 1.0, 0.0])
        cands = det._candidate_poses(hist, cur, 20, cfg)
        assert len(cands) > 0

    def test_distant_past_pose_excluded(self):
        det = _detector(detection_radius=2.0, min_separation_steps=5)
        cfg = det._cfg
        hist = self._history([[100.0, 100.0, 0.0]] * 20)
        cur  = np.array([0.0, 0.0, 0.0])
        cands = det._candidate_poses(hist, cur, 20, cfg)
        assert cands == []

    def test_sorted_by_distance(self):
        det = _detector(detection_radius=10.0, min_separation_steps=2)
        cfg = det._cfg
        # Poses at varying distances from current
        poses = [[3.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
                 [0.5, 0.0, 0.0], [4.0, 0.0, 0.0]]
        hist = self._history(poses + [[0.0, 0.0, 0.0]] * 5)
        cur  = np.array([0.0, 0.0, 0.0])
        cands = det._candidate_poses(hist, cur, len(hist), cfg)
        dists = [np.linalg.norm(p[:2] - cur[:2]) for _, p in cands]
        assert dists == sorted(dists)


# ── _verify_landmark_overlap ──────────────────────────────────────────

class TestLandmarkOverlap:
    def test_sufficient_overlap(self):
        det = _detector(min_landmark_overlap=0.3, min_shared_landmarks=2,
                        sensor_range=50.0)
        cfg = det._cfg
        # Landmarks close to both poses
        lms = {i: np.array([float(i), 0.0]) for i in range(10)}
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]), lms)
        past = np.array([1.0, 0.0, 0.0])
        curr = np.array([0.5, 0.0, 0.0])
        assert det._verify_landmark_overlap(slam, past, curr, cfg)

    def test_insufficient_overlap_far_apart(self):
        det = _detector(min_landmark_overlap=0.9, min_shared_landmarks=5,
                        sensor_range=2.0)
        cfg = det._cfg
        # Landmarks only near current pose
        lms = {i: np.array([float(i) * 0.1, 0.0]) for i in range(10)}
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]), lms)
        past = np.array([200.0, 0.0, 0.0])   # far away
        curr = np.array([0.0,   0.0, 0.0])
        assert not det._verify_landmark_overlap(slam, past, curr, cfg)

    def test_no_landmarks_returns_false(self):
        det  = _detector()
        cfg  = det._cfg
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]))
        assert not det._verify_landmark_overlap(
            slam, np.zeros(3), np.zeros(3), cfg
        )


# ── _apply_correction ─────────────────────────────────────────────────

class TestApplyCorrection:
    def test_correction_reduces_covariance_trace(self):
        det  = _detector()
        lms  = {i: np.array([float(i*2), float(i)]) for i in range(5)}
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]), lms)

        sigma_before = np.trace(slam._Sigma)
        past_pose    = np.array([1.0, 0.5, 0.1])
        det._apply_correction(slam, past_pose, slam.robot_pose)
        sigma_after  = np.trace(slam._Sigma)

        assert sigma_after < sigma_before, (
            "Applying a loop-closure correction should tighten covariance"
        )

    def test_correction_sigma_stays_symmetric(self):
        det  = _detector()
        lms  = {0: np.array([5.0, 5.0]), 1: np.array([-3.0, 2.0])}
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]), lms)
        det._apply_correction(slam, np.array([0.5, 0.3, 0.05]), slam.robot_pose)
        np.testing.assert_allclose(slam._Sigma, slam._Sigma.T, atol=1e-10)

    def test_correction_sigma_positive_semidefinite(self):
        det  = _detector()
        lms  = {i: np.array([float(i), float(i)]) for i in range(6)}
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]), lms)
        det._apply_correction(slam, np.array([1.0, 1.0, 0.2]), slam.robot_pose)
        eigvals = np.linalg.eigvalsh(slam._Sigma)
        assert np.all(eigvals >= -1e-9), "Covariance must remain PSD"

    def test_degenerate_coincident_poses_skipped(self):
        """Coincident poses (r ≈ 0) should not crash."""
        det  = _detector()
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]))
        pose = np.array([0.0, 0.0, 0.0])
        # Should not raise
        det._apply_correction(slam, pose, pose)


# ── Full pipeline: check() ────────────────────────────────────────────

class TestCheckPipeline:
    def _build_slam_with_history(self, n_history=20, n_lm=8):
        """Create a FakeSLAM with a closed-loop trajectory."""
        lms  = {i: np.array([float(i), float(i % 3)]) for i in range(n_lm)}
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]), lms)
        # History: robot walks away and comes back
        for i in range(n_history // 2):
            slam.pose_history.append(np.array([float(i) * 0.2, 0.0, 0.0]))
        for i in range(n_history // 2, 0, -1):
            slam.pose_history.append(np.array([float(i) * 0.2, 0.0, 0.0]))
        # Current pose ≈ start
        slam._mu[:3] = np.array([0.1, 0.0, 0.0])
        return slam

    def test_detection_fires_on_revisit(self):
        det  = _detector(detection_radius=5.0, min_separation_steps=5,
                         min_landmark_overlap=0.1, min_shared_landmarks=1,
                         sensor_range=100.0)
        slam = self._build_slam_with_history()
        closed = det.check(slam, current_step=len(slam.pose_history))
        assert closed
        assert det.n_closures == 1
        assert len(det.closure_pairs) == 1

    def test_cooldown_prevents_double_closure(self):
        det  = _detector(detection_radius=5.0, min_separation_steps=5,
                         min_landmark_overlap=0.1, min_shared_landmarks=1,
                         sensor_range=100.0, cooldown_steps=10)
        slam = self._build_slam_with_history()
        step = len(slam.pose_history)
        det.check(slam, current_step=step)      # first closure
        closed2 = det.check(slam, current_step=step + 1)  # should be blocked
        assert not closed2
        assert det.n_closures == 1

    def test_max_closures_respected(self):
        det  = _detector(detection_radius=5.0, min_separation_steps=5,
                         min_landmark_overlap=0.1, min_shared_landmarks=1,
                         sensor_range=100.0, cooldown_steps=0, max_closures=1)
        slam = self._build_slam_with_history()
        step = len(slam.pose_history)
        det.check(slam, current_step=step)
        closed2 = det.check(slam, current_step=step + 1)
        assert not closed2

    def test_insufficient_history_returns_false(self):
        det  = _detector(min_separation_steps=100)
        slam = FakeSLAM(np.array([0.0, 0.0, 0.0]))
        slam.pose_history = [np.array([0.0, 0.0, 0.0])] * 5
        assert not det.check(slam, current_step=5)
"""
Dataset Loaders
───────────────
Each loader yields: (timestep, u, observations, dt)

  timestep     : int
  u            : (2,) [v m/s, omega rad/s]
  observations : list of (2,) [range m, bearing rad]
  dt           : float seconds
"""

import csv
import math
import numpy as np
from pathlib import Path


def get_loader(config: dict):
    name = config["dataset"]["name"].lower()
    if name == "victoria_park":
        return VictoriaParkLoader(config)
    elif name == "simulated":
        return SimulatedLoader(config)
    elif name == "tum_rgbd":
        return TUMRGBDLoader(config)
    else:
        raise ValueError(f"Unknown dataset: {name!r}")


class VictoriaParkLoader:
    def __init__(self, config: dict):
        base = Path(config["dataset"]["path"])
        self._odo_path   = base / config["dataset"]["odometry_file"]
        self._obs_path   = base / config["dataset"]["observations_file"]
        self._gt_path    = base / config["dataset"].get("groundtruth_file", "groundtruth.csv")
        self._dt_default = config["motion"]["dt"]
        self._subsample  = int(config["dataset"].get("subsample", 10))

        for p in [self._odo_path, self._obs_path]:
            if not p.exists():
                raise FileNotFoundError(
                    f"Dataset file not found: {p}\n"
                    "Run  `pixi run download`  to generate it."
                )

    def __iter__(self):
        # Load all observations grouped by timestamp
        obs_map: dict[int, list] = {}
        with open(self._obs_path) as f:
            for row in csv.DictReader(f):
                t = int(row["timestamp_ms"])
                z = np.array([float(row["range"]), float(row["bearing"])])
                obs_map.setdefault(t, []).append(z)
        obs_timestamps = sorted(obs_map.keys())

        obs_ptr  = 0
        prev_ts  = None
        step_out = 0

        with open(self._odo_path) as f:
            for raw_i, row in enumerate(csv.DictReader(f)):
                if raw_i % self._subsample != 0:
                    continue

                ts    = int(row["timestamp_ms"])
                v     = float(row["v"])
                omega = float(row["omega"])
                u     = np.array([v, omega])

                if prev_ts is None:
                    dt = self._dt_default * self._subsample
                else:
                    dt = max((ts - prev_ts) * 1e-3, 1e-4)
                prev_ts = ts

                # Nearest-neighbour match to LIDAR timestamp
                while (obs_ptr + 1 < len(obs_timestamps)
                       and abs(obs_timestamps[obs_ptr + 1] - ts)
                           <= abs(obs_timestamps[obs_ptr] - ts)):
                    obs_ptr += 1

                if obs_timestamps:
                    nearest_t    = obs_timestamps[obs_ptr]
                    observations = (obs_map[nearest_t]
                                    if abs(nearest_t - ts) < 500 else [])
                else:
                    observations = []

                yield (step_out, u, observations, dt)
                step_out += 1

    def estimated_steps(self) -> int:
        total = sum(1 for _ in open(self._odo_path)) - 1
        return total // self._subsample

    def load_groundtruth(self) -> np.ndarray | None:
        if not self._gt_path.exists():
            return None
        rows = []
        with open(self._gt_path) as f:
            for row in csv.DictReader(f):
                rows.append([float(row["x"]), float(row["y"])])
        return np.array(rows)


class SimulatedLoader:
    def __init__(self, config: dict, seed: int = 42):
        rng = np.random.default_rng(seed)
        self._dt          = config["motion"]["dt"]
        self._total_steps = 500
        self._range_std   = config["sensor"]["range_noise_std"]
        self._bearing_std = config["sensor"]["bearing_noise_std"]
        self._max_range   = config["sensor"]["max_range"]
        self._v_noise     = config["motion"]["alpha3"] ** 0.5
        self._omega_noise = config["motion"]["alpha1"] ** 0.5
        self.true_landmarks = rng.uniform(-20, 20, (30, 2))
        self._rng = rng
        self._trajectory, self._controls = self._make_figure8()

    def _make_figure8(self):
        dt = self._dt
        poses, controls = [np.array([0.0, 0.0, 0.0])], []
        for t in range(self._total_steps):
            v, omega = 2.0, 0.5 * math.sin(0.5 * t * dt)
            controls.append(np.array([v, omega]))
            x, y, th = poses[-1]
            if abs(omega) < 1e-9:
                poses.append(np.array([x + v*dt*math.cos(th),
                                        y + v*dt*math.sin(th), th]))
            else:
                r = v / omega
                poses.append(np.array([
                    x - r*math.sin(th) + r*math.sin(th + omega*dt),
                    y + r*math.cos(th) - r*math.cos(th + omega*dt),
                    th + omega*dt]))
        return np.array(poses), controls

    def __iter__(self):
        rng = self._rng
        for i, u in enumerate(self._controls):
            u_noisy = u + rng.normal(0, [self._v_noise, self._omega_noise])
            pose    = self._trajectory[i]
            observations = []
            for lm in self.true_landmarks:
                dx, dy = lm - pose[:2]
                r   = math.sqrt(dx**2 + dy**2)
                phi = math.atan2(dy, dx) - pose[2]
                phi = (phi + math.pi) % (2*math.pi) - math.pi
                if r <= self._max_range:
                    observations.append(np.array([
                        r   + rng.normal(0, self._range_std),
                        phi + rng.normal(0, self._bearing_std),
                    ]))
            yield (i, u_noisy, observations, self._dt)

    def estimated_steps(self) -> int:
        return self._total_steps

    def load_groundtruth(self) -> np.ndarray:
        return self._trajectory[:, :2]

class TUMRGBDLoader:
    """
    Loader for TUM RGB-D benchmark sequences.

    Supports two common on-disk layouts:

    Layout A — MRPT/rawlog-derived (what you get from the MRPT mirror):
        <dataset_dir>/
            images/
                1305031102.167856_rgb.png   ← timestamp encoded in filename
            groundtruth.txt

    Layout B — Official TUM download (tgz from cvg.cit.tum.de):
        <dataset_dir>/
            rgb/
                1305031102.175304.png       ← timestamp IS the stem
            rgb.txt                         ← "timestamp  rgb/filename.png"
            groundtruth.txt

    Both layouts are auto-detected.  `rgb.txt` / `accelerometer.txt` are
    optional; if absent, frame timestamps are parsed from filenames directly.

    Yielded tuple (per the common loader contract):
        (step_idx, u, observations, dt)

    Where:
        u            = [v m/s,  ω rad/s]  derived from consecutive GT poses
        observations = []   (TUM has no LIDAR; VO supplies motion instead)
        dt           = time between frames [s]

    The ground-truth 6-DOF pose (tx, ty, tz, qx, qy, qz, qw) is projected
    to a planar (x, y, θ) pose for the 2-D EKF.  θ is the yaw extracted
    from the quaternion.  v and ω are computed by finite-differencing
    consecutive GT poses and dividing by dt.

    Attributes exposed for main.py / VO:
        .image_dir  : Path   — folder containing the RGB images
        .n_frames   : int    — total number of matched frames

    Config keys (under dataset:):
        path            : root directory of the sequence
        groundtruth_file: filename of GT file (default: groundtruth.txt)
        image_subdir    : override image subfolder (default: auto-detect)
        subsample       : use every Nth frame (default: 1)
        max_dt          : drop frames where dt > this value [s] (default: 0.5)
    """

    _GT_COMMENT = "#"
    _EXTS       = {".png", ".jpg", ".jpeg"}

    def __init__(self, config: dict):
        ds          = config["dataset"]
        self._base  = Path(ds["path"])
        self._gt_file = self._base / ds.get("groundtruth_file", "groundtruth.txt")
        self._subsample = int(ds.get("subsample", 1))
        self._max_dt    = float(ds.get("max_dt", 0.5))

        if not self._base.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self._base}")
        if not self._gt_file.exists():
            raise FileNotFoundError(f"Groundtruth file not found: {self._gt_file}")

        # ── Auto-detect image directory ───────────────────────────
        override = ds.get("image_subdir")
        if override:
            self.image_dir = self._base / override
        else:
            self.image_dir = self._detect_image_dir()

        # ── Load groundtruth ──────────────────────────────────────
        self._gt_poses = self._load_groundtruth_raw()   # list of (ts, x,y,θ)

        # ── Build frame list with matched GT ─────────────────────
        self._frames = self._build_frame_list()         # list of (ts, Path, x,y,θ)

        self.n_frames = len(self._frames)
        if self.n_frames == 0:
            raise ValueError(
                f"No frames could be matched to ground-truth in {self._base}.\n"
                "Check that image timestamps overlap with groundtruth.txt."
            )

    # ── Public helpers ────────────────────────────────────────────

    def estimated_steps(self) -> int:
        return math.ceil(self.n_frames / self._subsample)

    def load_groundtruth(self) -> np.ndarray:
        """Return (N, 2) array of [x, y] ground-truth positions."""
        return np.array([[x, y] for _, _, x, y, _ in self._frames])

    # ── Iteration ─────────────────────────────────────────────────

    def __iter__(self):
        frames = self._frames
        step   = 0

        for raw_i in range(0, len(frames), self._subsample):
            ts,  path, x,  y,  theta  = frames[raw_i]

            if raw_i == 0:
                prev_x, prev_y, prev_theta, prev_ts = x, y, theta, ts
                dt = config_dt = 1.0 / 30.0   # first frame — no diff available
                u  = np.array([0.0, 0.0])
            else:
                prev_i = max(0, raw_i - self._subsample)
                prev_ts, _, prev_x, prev_y, prev_theta = frames[prev_i]
                dt = max(ts - prev_ts, 1e-4)

                if dt > self._max_dt:
                    # Large gap — skip to avoid huge velocity spikes
                    prev_x, prev_y, prev_theta, prev_ts = x, y, theta, ts
                    continue

                # Planar velocity from finite differences
                dx    = x - prev_x
                dy    = y - prev_y
                dtheta = _wrap(theta - prev_theta)

                dist = math.sqrt(dx**2 + dy**2)
                # Sign of v: positive if motion is roughly along heading
                heading_vec = (math.cos(prev_theta), math.sin(prev_theta))
                motion_dot  = dx * heading_vec[0] + dy * heading_vec[1]
                v     = math.copysign(dist / dt, motion_dot)
                omega = dtheta / dt
                u     = np.array([v, omega])

            yield (step, u, [], dt)
            step += 1

    # ── Internal ──────────────────────────────────────────────────

    def _detect_image_dir(self) -> Path:
        """Return the folder containing RGB images (auto-detect layout)."""
        for candidate in ("images", "rgb"):
            p = self._base / candidate
            if p.is_dir():
                return p
        # Fallback: any subdirectory containing images
        for sub in sorted(self._base.iterdir()):
            if sub.is_dir() and any(f.suffix.lower() in self._EXTS
                                     for f in sub.iterdir()):
                return sub
        raise FileNotFoundError(
            f"Cannot find an image subdirectory in {self._base}. "
            "Expected 'images/' or 'rgb/' (or set dataset.image_subdir)."
        )

    def _load_groundtruth_raw(self) -> list:
        """
        Parse groundtruth.txt → list of (timestamp, x, y, yaw).

        Handles:
          - Comment lines starting with '#'
          - 8-column format: ts tx ty tz qx qy qz qw
        """
        poses = []
        with open(self._gt_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(self._GT_COMMENT):
                    continue
                parts = line.split()
                if len(parts) < 8:
                    continue
                ts              = float(parts[0])
                tx, ty, tz      = float(parts[1]), float(parts[2]), float(parts[3])
                qx, qy, qz, qw  = (float(parts[4]), float(parts[5]),
                                    float(parts[6]), float(parts[7]))
                yaw = _quat_to_yaw(qx, qy, qz, qw)
                poses.append((ts, tx, ty, yaw))
        return poses

    def _build_frame_list(self) -> list:
        """
        Match each image file to the nearest ground-truth pose.

        Returns list of (timestamp, path, x, y, theta) sorted by timestamp.
        Frames with no GT match within 50 ms are silently dropped.
        """
        # ── Collect image timestamps ──────────────────────────────
        rgb_txt = self._base / "rgb.txt"
        if rgb_txt.exists():
            img_entries = self._parse_rgb_txt(rgb_txt)
        else:
            img_entries = self._timestamps_from_filenames()

        if not img_entries:
            return []

        # ── Build GT lookup (sorted by timestamp) ────────────────
        gt = self._gt_poses
        if not gt:
            return []

        gt_ts  = np.array([e[0] for e in gt])

        # ── Associate each image to nearest GT pose ───────────────
        matched = []
        MAX_DIFF = 0.05   # 50 ms

        for img_ts, img_path in img_entries:
            idx      = int(np.argmin(np.abs(gt_ts - img_ts)))
            gt_entry = gt[idx]
            if abs(gt_entry[0] - img_ts) <= MAX_DIFF:
                matched.append((img_ts, img_path,
                                 gt_entry[1], gt_entry[2], gt_entry[3]))

        matched.sort(key=lambda e: e[0])
        return matched

    def _parse_rgb_txt(self, rgb_txt: Path) -> list:
        """
        Parse TUM official rgb.txt:
            # timestamp filename
            1305031102.175304 rgb/1305031102.175304.png
        Returns list of (timestamp, Path).
        """
        entries = []
        with open(rgb_txt) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                ts   = float(parts[0])
                path = self._base / parts[1]
                if path.exists():
                    entries.append((ts, path))
        return entries

    def _timestamps_from_filenames(self) -> list:
        """
        Parse timestamps from image filenames.

        Handles:
          MRPT layout:  1305031102.167856_rgb.png  → 1305031102.167856
          Official TUM: 1305031102.175304.png       → 1305031102.175304
        """
        entries = []
        for p in sorted(self._image_files()):
            stem = p.stem                  # e.g. "1305031102.167856_rgb"
            # Strip trailing _rgb / _depth / _color suffix if present
            stem = stem.split("_")[0]
            try:
                ts = float(stem)
                entries.append((ts, p))
            except ValueError:
                continue   # non-timestamp filename — skip
        return entries

    def _image_files(self):
        return [p for p in self.image_dir.iterdir()
                if p.is_file() and p.suffix.lower() in self._EXTS]


# ── Quaternion → yaw helper ────────────────────────────────────────────

def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """
    Extract the yaw (rotation around Z) from a quaternion.
    This projects 3-D orientation onto the horizontal plane — correct
    for a ground robot with small pitch/roll.
    """
    # Standard ZYX Euler yaw formula
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi
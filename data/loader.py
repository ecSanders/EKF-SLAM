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
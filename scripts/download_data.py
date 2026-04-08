"""
Dataset Downloader & Converter — Victoria Park
───────────────────────────────────────────────
Converts the three MRPT .mat files into CSVs for the SLAM pipeline.

Files in the tarball:
  aa3_dr.mat    — odometry:  speed (m/s), steering (rad), time (int32 ms)
  aa3_lsr2.mat  — LIDAR:     LASER (7249 x 361 uint16 cm), TLsr (timestamps)
  aa3_gpsx.mat  — GPS:       La_m (northing→y), Lo_m (easting→x), timeGps

Output CSVs:
  data/victoria_park/odometry.csv      timestamp_ms, v, omega
  data/victoria_park/observations.csv  timestamp_ms, range, bearing
  data/victoria_park/groundtruth.csv   timestamp_ms, x, y

Bug fixes applied
─────────────────
  1. Steering sign negated — raw field convention is opposite to RH standard
  2. Beam→bearing mapping corrected: bearing = π/2 - beam * resolution
     (beam 0 = LEFT = +90°, beam 180 = FORWARD = 0°, beam 360 = RIGHT = -90°)
  3. Sensor offset applied — SICK LMS is 3.78 m ahead of rear axle;
     observations are transformed to rear-axle (robot state) frame
"""

import sys
import tarfile
import urllib.request
import math
from pathlib import Path

import numpy as np

# ── Download mirror ───────────────────────────────────────────────────────────
MRPT_URL   = "http://downloads.sourceforge.net/mrpt/dataset_victoria_park.tar.gz"
OUTPUT_DIR = Path("data/victoria_park")

# ── Vehicle parameters ────────────────────────────────────────────────────────
WHEELBASE  = 2.83   # metres — ACFR Land Rover
MAX_STEER  = 0.5    # radians — clamp noisy readings

# ── SICK LMS 200 parameters ───────────────────────────────────────────────────
LASER_RANGE_MAX  = 8000                            # cm (80 m)
LASER_RANGE_MIN  = 50                              # cm
LASER_FOV        = math.pi                         # 180°
LASER_BEAMS      = 361
LASER_RESOLUTION = LASER_FOV / (LASER_BEAMS - 1)  # rad/beam
LASER_OFFSET_X   = 3.78                            # metres ahead of rear axle

# ── Tree extraction ───────────────────────────────────────────────────────────
TREE_MAX_RANGE   = 3000   # cm
TREE_CLUSTER_GAP = 200    # cm — gap that splits clusters
TREE_MIN_BEAMS   = 1
TREE_MAX_BEAMS   = 20


# ─────────────────────────────────────────────────────────────────────────────

def download_victoria_park():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if (OUTPUT_DIR / "odometry.csv").exists() and (OUTPUT_DIR / "observations.csv").exists():
        print("[Download] CSVs already present — delete them to re-convert.")
        return

    tarball = OUTPUT_DIR / "dataset_victoria_park.tar.gz"
    if not tarball.exists():
        print("[Download] Fetching MRPT mirror ...")
        if not _fetch(MRPT_URL, tarball):
            _print_manual()
            sys.exit(1)

    print("[Download] Extracting tarball ...")
    with tarfile.open(tarball) as tf:
        tf.extractall(OUTPUT_DIR)

    dr_path  = _find(OUTPUT_DIR, "aa3_dr.mat")
    lsr_path = _find(OUTPUT_DIR, "aa3_lsr2.mat")
    gps_path = _find(OUTPUT_DIR, "aa3_gpsx.mat")

    if not dr_path or not lsr_path:
        print("[Error] aa3_dr.mat / aa3_lsr2.mat not found after extraction.")
        sys.exit(1)

    _convert(dr_path, lsr_path, gps_path)
    print("\n[Done]  Run:  pixi run run")


# ─────────────────────────────────────────────────────────────────────────────

def _convert(dr_path, lsr_path, gps_path):
    from scipy.io import loadmat

    print("[Convert] Loading aa3_dr.mat ...")
    dr       = loadmat(str(dr_path))
    speed    = dr["speed"].flatten().astype(float)
    steering = dr["steering"].flatten().astype(float)
    t_dr     = dr["time"].flatten().astype(np.int64)

    print("[Convert] Loading aa3_lsr2.mat ...")
    lsr   = loadmat(str(lsr_path))
    laser = lsr["LASER"].astype(np.int32)
    t_lsr = lsr["TLsr"].flatten().astype(np.int64)

    # ── odometry.csv ─────────────────────────────────────────────
    # FIX 1: negate steering — raw convention is opposite to RH standard
    print(f"[Convert] Writing odometry.csv ({len(t_dr)} rows) ...")
    with open(OUTPUT_DIR / "odometry.csv", "w") as f:
        f.write("timestamp_ms,v,omega\n")
        for i in range(len(t_dr)):
            v  = float(speed[i])
            sa = float(np.clip(-steering[i], -MAX_STEER, MAX_STEER))
            omega = v * math.tan(sa) / WHEELBASE
            f.write(f"{t_dr[i]},{v:.6f},{omega:.6f}\n")

    # ── observations.csv ─────────────────────────────────────────
    print(f"[Convert] Extracting trees from {len(t_lsr)} LIDAR scans ...")
    total_obs = 0
    with open(OUTPUT_DIR / "observations.csv", "w") as f:
        f.write("timestamp_ms,range,bearing\n")
        for i in range(len(t_lsr)):
            for r_m, bearing in _extract_trees(laser[i]):
                f.write(f"{t_lsr[i]},{r_m:.4f},{bearing:.6f}\n")
                total_obs += 1
    print(f"[Convert] {total_obs} tree observations written.")

    # ── groundtruth.csv ───────────────────────────────────────────
    if gps_path:
        print("[Convert] Writing groundtruth.csv (GPS) ...")
        gps = loadmat(str(gps_path))
        la  = gps["La_m"].flatten()   # northing → y
        lo  = gps["Lo_m"].flatten()   # easting  → x
        t_g = gps["timeGps"].flatten().astype(np.int64)
        with open(OUTPUT_DIR / "groundtruth.csv", "w") as f:
            f.write("timestamp_ms,x,y\n")
            for i in range(len(t_g)):
                f.write(f"{t_g[i]},{lo[i]:.4f},{la[i]:.4f}\n")
        print(f"[Convert] {len(t_g)} GPS fixes written.")


# ─────────────────────────────────────────────────────────────────────────────

def _extract_trees(scan: np.ndarray) -> list[tuple[float, float]]:
    """
    Extract tree landmarks from one SICK LMS scan.
    Returns list of (range_m, bearing_rad) in the robot (rear-axle) frame.

    FIX 2: bearing = π/2 - beam * resolution
            (beam 0 → LEFT +90°, beam 180 → FORWARD 0°, beam 360 → RIGHT -90°)
    FIX 3: transform from sensor frame (3.78 m ahead) to robot frame
    """
    valid = (scan >= LASER_RANGE_MIN) & (scan <= TREE_MAX_RANGE)
    trees = []

    i = 0
    while i < LASER_BEAMS:
        if not valid[i]:
            i += 1
            continue

        j = i
        while (j + 1 < LASER_BEAMS
               and valid[j + 1]
               and abs(int(scan[j + 1]) - int(scan[j])) < TREE_CLUSTER_GAP):
            j += 1

        width = j - i + 1
        if TREE_MIN_BEAMS <= width <= TREE_MAX_BEAMS:
            centre_beam     = (i + j) // 2
            r_cm            = float(np.min(scan[i:j+1]))
            r_m             = r_cm / 100.0

            # FIX 2 — correct beam-to-bearing mapping
            bearing_sensor  = math.pi / 2.0 - centre_beam * LASER_RESOLUTION

            # FIX 3 — translate from sensor frame to robot (rear-axle) frame
            lx_sensor = r_m * math.cos(bearing_sensor)
            ly_sensor = r_m * math.sin(bearing_sensor)

            lx_robot  = lx_sensor + LASER_OFFSET_X
            ly_robot  = ly_sensor

            r_robot      = math.sqrt(lx_robot**2 + ly_robot**2)
            bearing_robot = math.atan2(ly_robot, lx_robot)

            trees.append((r_robot, bearing_robot))

        i = j + 1

    return trees


# ─────────────────────────────────────────────────────────────────────────────

def _find(base: Path, name: str) -> Path | None:
    matches = list(base.rglob(name))
    return matches[0] if matches else None


def _fetch(url: str, dest: Path) -> bool:
    def _bar(n, bs, total):
        if total > 0:
            pct = min(n * bs / total * 100, 100)
            print(f"\r  [{'#' * int(pct//2):<50}] {pct:5.1f}%", end="", flush=True)
    try:
        urllib.request.urlretrieve(url, dest, reporthook=_bar)
        print()
        return True
    except Exception as e:
        print(f"\n  [Failed] {e}")
        dest.unlink(missing_ok=True)
        return False


def _print_manual():
    print("\n[Download] Please manually download:")
    print("  http://downloads.sourceforge.net/mrpt/dataset_victoria_park.tar.gz")
    print(f"  Place in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    download_victoria_park()
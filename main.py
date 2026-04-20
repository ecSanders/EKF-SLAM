"""
EKF-SLAM  —  Main Entry Point
──────────────────────────────
Run with:  pixi run run
"""

import sys
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm
from loguru import logger

from utils.config_loader import load_config
from slam.ekf_slam import EKFSLAM
from slam.visual_odometry import build_visual_odometry
from slam.loop_closure import build_loop_closure
from data.loader import get_loader
from utils.math_utils import rmse


def setup_logging(level: str):
    logger.remove()
    logger.add(sys.stderr, level=level,
               format="<green>{time:HH:mm:ss}</green> | {level} | {message}")
    Path("results").mkdir(exist_ok=True)
    logger.add("results/slam.log", level="DEBUG", rotation="10 MB")


def main():
    config = load_config("config/params.yaml")
    setup_logging(config["output"]["log_level"])
    logger.info(f"Dataset  : {config['dataset']['name']}")
    logger.info(f"Subsample: every {config['dataset'].get('subsample', 10)}th row")
    logger.info(f"Max lm   : {config['data_association'].get('max_landmarks', 150)}")

    slam   = EKFSLAM(config)
    loader = get_loader(config)
    vo     = build_visual_odometry(config)
    lc     = build_loop_closure(config)

    if vo is not None:
        # Share world landmarks with VO so it can project them into frames
        if hasattr(loader, "true_landmarks"):
            vo._cfg.world_features = loader.true_landmarks
        logger.info("Visual odometry: ENABLED  "
                    f"(weight={config['visual_odometry'].get('weight', 0.5):.2f})")
    else:
        logger.info("Visual odometry: disabled")

    if lc is not None:
        logger.info("Loop closure:    ENABLED  "
                    f"(radius={config['loop_closure'].get('detection_radius', 3.0):.1f} m)")
    else:
        logger.info("Loop closure:    disabled")
    total  = loader.estimated_steps() if hasattr(loader, "estimated_steps") else None

    t_start  = time.perf_counter()
    last_log = t_start

    try:
        pbar = tqdm(loader, total=total, unit="step", dynamic_ncols=True)
        for step_idx, (timestep, u, raw_observations, dt) in enumerate(pbar):
            # ── Visual-odometry fusion ──────────────────────────────
            if vo is not None:
                vo_weight = config["visual_odometry"].get("weight", 0.5)
                u_vo      = np.array(vo.update(slam.robot_pose, dt))
                u         = (1.0 - vo_weight) * u + vo_weight * u_vo
            # ───────────────────────────────────────────────────────
            slam.predict(u, dt)
            if raw_observations is not None and len(raw_observations) > 0:
                slam.update_with_association(raw_observations)

            # ── Loop closure ────────────────────────────────────────
            if lc is not None:
                lc.check(slam, step_idx)
            # ───────────────────────────────────────────────────────

            slam.pose_history.append(slam.robot_pose)

            now = time.perf_counter()
            if now - last_log >= 5.0:
                elapsed  = now - t_start
                rate = (step_idx + 1) / elapsed
                eta  = (total - step_idx - 1) / rate if total else float("nan")
                postfix = {
                    "lm":     slam.n_landmarks,
                    "state":  slam.state_size,
                    "step/s": f"{rate:.0f}",
                    "ETA":    f"{eta/60:.1f}min" if not np.isnan(eta) else "?",
                }
                if vo is not None:
                    postfix["vo_inliers"] = f"{vo.inlier_ratio:.0%}"
                if lc is not None:
                    postfix["lc"] = lc.n_closures
                pbar.set_postfix(postfix)
                last_log = now

    except KeyboardInterrupt:
        logger.warning("Interrupted — saving partial results ...")

    elapsed = time.perf_counter() - t_start
    logger.info(f"Finished {len(slam.pose_history)} steps in {elapsed:.1f}s "
                f"({len(slam.pose_history)/max(elapsed,1):.0f} steps/s)")
    logger.info(f"Landmarks mapped: {slam.n_landmarks}")
    if lc is not None:
        logger.info(f"Loop closures:   {lc.n_closures}")

    trajectory  = np.array(slam.pose_history)
    lm_pos      = (np.array(list(slam.landmark_positions.values()))
                   if slam.n_landmarks else np.empty((0, 2)))
    groundtruth = None

    if hasattr(loader, "load_groundtruth"):
        groundtruth = loader.load_groundtruth()
        if groundtruth is not None and len(trajectory) > 0:
            T   = min(len(trajectory), len(groundtruth))
            err = rmse(trajectory[:T, :2], groundtruth[:T, :2])
            logger.success(f"Position RMSE: {err:.4f} m")

    if config["output"]["save_results"] and len(trajectory) > 0:
        out  = Path(config["output"]["results_dir"]) / "run_latest.npz"
        save = dict(trajectory=trajectory, landmarks=lm_pos)
        if groundtruth is not None:
            save["groundtruth"] = groundtruth
        np.savez(out, **save)
        logger.info(f"Saved → {out}   |   Run `pixi run visualize` to plot.")

    _final_plot(slam, groundtruth, lm_pos, lc)


def _final_plot(slam, groundtruth, lm_pos, lc=None):
    from utils.visualization import plot_map, plot_trajectory_rmse
    import matplotlib.pyplot as plt
    gt_xy = groundtruth[:, :2] if groundtruth is not None else None
    plot_map(slam, ground_truth_poses=gt_xy,
             title="EKF-SLAM — Final Map", save_path="results/final_map.png",
             loop_closure_pairs=lc.closure_pairs if lc else None,
             pose_history=slam.pose_history)
    if groundtruth is not None and len(slam.pose_history) > 0:
        traj = np.array(slam.pose_history)
        T    = min(len(traj), len(groundtruth))
        plot_trajectory_rmse(traj[:T, :2], groundtruth[:T, :2],
                              save_path="results/rmse.png")
    plt.show()


if __name__ == "__main__":
    main()
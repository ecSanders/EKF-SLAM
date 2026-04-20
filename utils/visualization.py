"""
Visualization Utilities
────────────────────────
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def plot_map(slam, ground_truth_poses=None, ground_truth_landmarks=None,
             title="EKF-SLAM Result", save_path=None,
             loop_closure_pairs=None, pose_history=None):
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.grid(True, alpha=0.3)

    history = pose_history if pose_history is not None else slam.pose_history

    if history:
        traj = np.array(history)
        ax.plot(traj[:, 0], traj[:, 1], "b-", lw=1.5, label="Estimated", zorder=3)
        ax.plot(traj[0, 0],  traj[0, 1],  "gs", ms=10, label="Start", zorder=5)
        ax.plot(traj[-1, 0], traj[-1, 1], "r*", ms=12, label="End",   zorder=5)

        # Draw loop closure connections
        if loop_closure_pairs:
            for past_step, curr_step in loop_closure_pairs:
                if past_step < len(traj) and curr_step < len(traj):
                    p0 = traj[past_step, :2]
                    p1 = traj[curr_step, :2]
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                            color="darkorange", lw=1.2, alpha=0.7,
                            linestyle="--", zorder=4)
                    ax.plot(p0[0], p0[1], "o", color="darkorange",
                            ms=6, zorder=5)
                    ax.plot(p1[0], p1[1], "o", color="darkorange",
                            ms=6, zorder=5)
            # Add a legend entry for loop closures
            ax.plot([], [], color="darkorange", lw=1.2, linestyle="--",
                    label=f"Loop closures ({len(loop_closure_pairs)})")

    if ground_truth_poses is not None:
        ax.plot(ground_truth_poses[:, 0], ground_truth_poses[:, 1],
                "k--", lw=1, alpha=0.6, label="Ground truth", zorder=2)

    for lm_id, pos in slam.landmark_positions.items():
        idx = slam._landmarks[lm_id]
        cov = slam._Sigma[idx:idx+2, idx:idx+2]
        _draw_ellipse(ax, pos, cov)
        ax.plot(pos[0], pos[1], "b^", ms=5, zorder=4)

    if ground_truth_landmarks is not None:
        ax.plot(ground_truth_landmarks[:, 0], ground_truth_landmarks[:, 1],
                "r^", ms=8, label="True landmarks", zorder=4)

    ax.legend(loc="upper right")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualization] Saved → {save_path}")
    return fig, ax


def plot_trajectory_rmse(estimated, ground_truth, save_path=None):
    errors = np.linalg.norm(estimated - ground_truth, axis=1)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(errors, color="crimson", lw=1.2)
    ax.fill_between(range(len(errors)), errors, alpha=0.2, color="crimson")
    ax.set_xlabel("Timestep"); ax.set_ylabel("Position error (m)")
    ax.set_title("Robot Pose RMSE over Time"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax


def _draw_ellipse(ax, mean, cov, n_std=2.0, color="blue", alpha=0.15):
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0)
    angle   = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    ell = Ellipse(xy=mean, width=2*n_std*np.sqrt(eigvals[0]),
                  height=2*n_std*np.sqrt(eigvals[1]), angle=angle,
                  edgecolor=color, facecolor=color, alpha=alpha, lw=1.0, zorder=2)
    ax.add_patch(ell)
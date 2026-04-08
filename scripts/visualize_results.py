"""
Visualize saved SLAM results.
Usage:  pixi run visualize
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/run_latest.npz")
    args = parser.parse_args()

    path = Path(args.results)
    if not path.exists():
        print(f"No results at {path}. Run `pixi run run` first.")
        return

    data        = np.load(path, allow_pickle=True)
    trajectory  = data["trajectory"]
    groundtruth = data["groundtruth"] if "groundtruth" in data else None
    landmarks   = data["landmarks"]   if "landmarks"   in data else None

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    ax = axes[0]
    ax.set_title("EKF-SLAM Map"); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.plot(trajectory[:, 0], trajectory[:, 1], "b-", lw=1.5, label="Estimated")
    if groundtruth is not None:
        ax.plot(groundtruth[:, 0], groundtruth[:, 1], "k--", lw=1, alpha=0.6, label="Ground truth")
    if landmarks is not None and len(landmarks):
        ax.scatter(landmarks[:, 0], landmarks[:, 1], marker="^", c="blue", s=60, zorder=5, label="Landmarks")
    ax.plot(trajectory[0, 0], trajectory[0, 1], "gs", ms=10, label="Start")
    ax.plot(trajectory[-1, 0], trajectory[-1, 1], "r*", ms=12, label="End")
    ax.legend()

    ax2 = axes[1]
    ax2.set_title("Position Error over Time")
    ax2.set_xlabel("Timestep"); ax2.set_ylabel("Error (m)"); ax2.grid(True, alpha=0.3)
    if groundtruth is not None:
        T = min(len(trajectory), len(groundtruth))
        errors = np.linalg.norm(trajectory[:T, :2] - groundtruth[:T, :2], axis=1)
        ax2.plot(errors, color="crimson", lw=1.2)
        ax2.fill_between(range(len(errors)), errors, alpha=0.2, color="crimson")
        final_rmse = np.sqrt(np.mean(errors**2))
        ax2.set_title(f"Position Error  (RMSE: {final_rmse:.3f} m)")
    else:
        ax2.text(0.5, 0.5, "No ground truth", ha="center", va="center",
                 transform=ax2.transAxes, fontsize=12)

    plt.tight_layout()
    out = path.parent / "map_plot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")
    plt.show()


if __name__ == "__main__":
    main()
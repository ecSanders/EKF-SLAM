# EKF-SLAM

A clean, well-documented Extended Kalman Filter SLAM implementation in Python.

## Quick Start

```bash
# 1. Install pixi  (https://pixi.sh)
curl -fsSL https://pixi.sh/install.sh | sh

# 2. Clone & enter
git clone <your-repo> && cd ekf-slam

# 3. Install all dependencies (one command)
pixi install

# 4. Run with the built-in simulated dataset (no download needed)
pixi run run

# 5. Or download the Victoria Park dataset and use it
pixi run download
# then set  dataset.name: victoria_park  in config/params.yaml
pixi run run

# 6. Visualize saved results
pixi run visualize

# 7. Run tests
pixi run test
```

## Project Structure

```
ekf-slam/
├── pixi.toml                  # Dependencies & tasks
├── config/
│   └── params.yaml            # All tunable parameters
├── slam/
│   ├── ekf_slam.py            # Main EKF-SLAM class
│   ├── motion_model.py        # Velocity motion model + Jacobian
│   ├── measurement_model.py   # Range-bearing sensor model + Jacobian
│   └── data_association.py    # NN / ML data association with gating
├── data/
│   └── loader.py              # Victoria Park + Simulated loaders
├── utils/
│   ├── math_utils.py          # wrap_angle, rmse, Mahalanobis distance
│   ├── visualization.py       # Matplotlib map & RMSE plots
│   └── config_loader.py       # YAML loader with validation
├── scripts/
│   ├── download_data.py       # Fetch & convert Victoria Park .mat
│   └── visualize_results.py   # Standalone results viewer
├── tests/
│   ├── test_motion_model.py
│   └── test_ekf_slam.py
└── main.py                    # Entry point
```

## Algorithm

```
For each timestep t:

  ┌─ PREDICT ─────────────────────────────────────────┐
  │  μ_t|t-1 = g(μ_t-1, u_t)                         │
  │  Σ_t|t-1 = F · Σ_t-1 · Fᵀ + Q                   │
  └───────────────────────────────────────────────────┘

  For each observation z:

  ┌─ DATA ASSOCIATION ─────────────────────────────────┐
  │  Match z to known landmark j via Mahalanobis dist  │
  │  If no match → add new landmark to state           │
  └────────────────────────────────────────────────────┘

  ┌─ UPDATE ───────────────────────────────────────────┐
  │  ẑ = h(μ_t|t-1, j)                                │
  │  H = ∂h/∂μ                                        │
  │  K = Σ Hᵀ (H Σ Hᵀ + R)⁻¹                        │
  │  μ_t = μ_t|t-1 + K(z - ẑ)                        │
  │  Σ_t = (I - KH) Σ_t|t-1                           │
  └────────────────────────────────────────────────────┘
```

## Datasets

| Dataset | Type | Download |
|---------|------|----------|
| Victoria Park | Real — outdoor, LIDAR, trees as landmarks | `pixi run download` |
| Simulated | Synthetic figure-8 with random landmarks | Built-in (no download) |
| TUM RGB-D | Real — indoor, camera+depth | https://cvg.cit.tum.de/data/datasets/rgbd-dataset |
| EuRoC MAV | Real — drone, stereo+IMU | https://rpg.ifi.uzh.ch/ |

## Configuration

All parameters live in `config/params.yaml`. Key ones:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `motion.alpha1–4` | 0.1, 0.05… | Odometry noise scaling |
| `sensor.range_noise_std` | 0.5 m | Range measurement noise |
| `sensor.bearing_noise_std` | 0.087 rad | Bearing measurement noise (~5°) |
| `data_association.method` | `ml` | `ml` (max likelihood) or `nn` (nearest neighbour) |
| `data_association.gate_threshold` | 5.991 | Chi-squared 95% gate (2-DOF) |
| `dataset.name` | `simulated` | `simulated` or `victoria_park` |

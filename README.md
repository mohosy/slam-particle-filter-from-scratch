# Particle Filter SLAM from Scratch

GPS-denied localization and occupancy grid mapping using a particle filter, built entirely from scratch with NumPy.

## Overview

This project implements a complete SLAM (Simultaneous Localization and Mapping) pipeline for GPS-denied environments:

- **Particle Filter Localization** — Monte Carlo localization with low-variance systematic resampling and adaptive N_eff thresholding
- **Occupancy Grid Mapping** — Log-odds Bayesian updates with Bresenham ray tracing
- **Sensor Simulation** — 2D LiDAR (60-beam, 360°) and IMU with configurable noise
- **V&V Framework** — 6 scenarios with fault injection (sensor dropout, noise scaling, clock jitter) and pass/fail criteria

## Architecture

```
┌─────────────┐     IMU (v, ω)      ┌──────────────────┐
│   Robot      │ ──────────────────► │  Particle Filter  │
│  (ground     │                     │  predict()        │
│   truth)     │     LiDAR scan      │  update()         │
│              │ ──────────────────► │  resample()       │
└─────────────┘                     └────────┬─────────┘
                                             │ estimated pose
                                    ┌────────▼─────────┐
                                    │  Occupancy Grid   │
                                    │  log-odds update  │
                                    └──────────────────┘
```

**Prediction step**: IMU provides noisy velocity commands → particles propagated with differential-drive motion model + Gaussian noise.

**Update step**: LiDAR scan compared against expected scan from each particle's pose via ray casting → weights computed using Gaussian scan likelihood.

**Resampling**: Low-variance systematic resampling triggered when N_eff < 50% of particle count.

**Mapping**: Best-estimate pose used to update log-odds occupancy grid via Bresenham ray tracing. Log-odds clamped to [-5, 5].

## Quick Start

```bash
pip install numpy matplotlib
python main.py        # SLAM demo with visualization
python run_vv.py      # V&V test suite (6 scenarios)
```

## V&V Scenarios

| Scenario | Faults | RMSE Threshold | Map Accuracy |
|---|---|---|---|
| open_field | None | 0.5 m | 85% |
| dense_obstacles | None | 0.8 m | 75% |
| narrow_corridor | None | 0.6 m | 80% |
| sensor_degraded | 30% dropout, 3× noise | 1.5 m | 60% |
| time_skew_stress | 20 ms clock jitter | 1.0 m | 70% |
| full_degradation | All faults combined | 2.0 m | 55% |

## File Structure

```
src/
  utils.py              # angle wrap, bresenham, coord transforms
  world.py              # procedural terrain + ray casting
  robot.py              # differential-drive kinematics
  sensors.py            # LiDAR + IMU simulation
  particle_filter.py    # PF: predict/update/resample
  occupancy_grid.py     # log-odds Bayesian occupancy mapping
  slam.py               # orchestrator fusing PF + mapping
vv/
  fault_injection.py    # sensor dropout, noise scaling, time skew
  scenarios.py          # 6 scenario configs with thresholds
  metrics.py            # RMSE, map accuracy, convergence
  runner.py             # runs scenarios, prints report
viz/
  visualizer.py         # 3-panel matplotlib visualization
main.py                 # demo entry point
run_vv.py               # V&V entry point
```

## Key Algorithms

- **Particle Filter**: Predict with differential-drive motion model + Gaussian noise, update with LiDAR scan likelihood, low-variance systematic resampling with adaptive N_eff trigger
- **Occupancy Grid**: Log-odds Bayesian update, Bresenham ray tracing for free/occupied classification, clamp to [-5, 5]
- **Ray Casting**: Bresenham line algorithm on discrete grid for simulated LiDAR
- **Fault Injection**: Wraps sensor classes to inject dropout, noise amplification, and clock skew for V&V testing

## Dependencies

- Python 3.8+
- NumPy
- Matplotlib

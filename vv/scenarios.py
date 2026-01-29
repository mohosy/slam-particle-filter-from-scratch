"""V&V scenario configurations."""

import numpy as np
from src.world import World


def _corridor_world(seed=100):
    """Create a narrow corridor world."""
    w = World(width=30, height=30, resolution=0.1, seed=seed)
    # clear interior and add corridor walls
    w.grid[:] = 0
    w.grid[0, :] = 1
    w.grid[-1, :] = 1
    w.grid[:, 0] = 1
    w.grid[:, -1] = 1
    # horizontal corridor walls
    cy = w.grid_h // 2
    wall_half = 15  # 1.5m half-width corridor
    w.grid[:, :cy - wall_half] = 1
    w.grid[:, cy + wall_half:] = 1
    # add some obstacles inside corridor
    for x in range(50, w.grid_w - 50, 80):
        w._fill_circle(x * 0.1, cy * 0.1, 0.3)
    return w


def _dense_world(seed=77):
    """Create a world with many obstacles."""
    w = World(width=30, height=30, resolution=0.1, seed=seed)
    rng = np.random.RandomState(seed + 1)
    for _ in range(25):
        cx = rng.uniform(3, 27)
        cy = rng.uniform(3, 27)
        r = rng.uniform(0.3, 0.8)
        w._fill_circle(cx, cy, r)
    return w


SCENARIOS = {
    "open_field": {
        "world_seed": 42,
        "world_fn": lambda: World(width=30, height=30, resolution=0.1, seed=42),
        "start": (15, 15, 0),
        "num_steps": 200,
        "num_particles": 300,
        "faults": {},
        "rmse_threshold": 0.5,
        "map_accuracy_threshold": 0.85,
    },
    "dense_obstacles": {
        "world_fn": lambda: _dense_world(),
        "start": (15, 15, 0),
        "num_steps": 200,
        "num_particles": 300,
        "faults": {},
        "rmse_threshold": 0.8,
        "map_accuracy_threshold": 0.75,
    },
    "narrow_corridor": {
        "world_fn": lambda: _corridor_world(),
        "start": (5, 15, 0),
        "num_steps": 150,
        "num_particles": 300,
        "faults": {},
        "rmse_threshold": 0.6,
        "map_accuracy_threshold": 0.80,
    },
    "sensor_degraded": {
        "world_fn": lambda: World(width=30, height=30, resolution=0.1, seed=42),
        "start": (15, 15, 0),
        "num_steps": 200,
        "num_particles": 300,
        "faults": {"lidar_dropout": 0.3, "lidar_noise_mult": 3.0},
        "rmse_threshold": 1.5,
        "map_accuracy_threshold": 0.60,
    },
    "time_skew_stress": {
        "world_fn": lambda: World(width=30, height=30, resolution=0.1, seed=42),
        "start": (15, 15, 0),
        "num_steps": 200,
        "num_particles": 300,
        "faults": {"time_skew_std": 0.02},
        "rmse_threshold": 1.0,
        "map_accuracy_threshold": 0.70,
    },
    "full_degradation": {
        "world_fn": lambda: World(width=30, height=30, resolution=0.1, seed=42),
        "start": (15, 15, 0),
        "num_steps": 200,
        "num_particles": 300,
        "faults": {"lidar_dropout": 0.3, "lidar_noise_mult": 3.0, "time_skew_std": 0.02},
        "rmse_threshold": 2.0,
        "map_accuracy_threshold": 0.55,
    },
}

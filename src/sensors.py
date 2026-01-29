"""LiDAR and IMU sensor simulation with configurable noise."""

import numpy as np
from src.utils import wrap_angle


class LiDAR:
    """Simulated 2D LiDAR scanner."""

    def __init__(self, num_beams=60, max_range=10.0, noise_std=0.05, fov=2 * np.pi):
        self.num_beams = num_beams
        self.max_range = max_range
        self.noise_std = noise_std
        self.fov = fov
        self.angles = np.linspace(-fov / 2, fov / 2, num_beams, endpoint=False)

    def scan(self, world, x, y, theta, rng=None):
        """Return array of range measurements."""
        if rng is None:
            rng = np.random.RandomState()
        ranges = np.zeros(self.num_beams)
        for i, a in enumerate(self.angles):
            global_angle = wrap_angle(theta + a)
            r = world.ray_cast(x, y, global_angle, self.max_range)
            noise = rng.normal(0, self.noise_std)
            ranges[i] = np.clip(r + noise, 0, self.max_range)
        return ranges


class IMU:
    """Simulated IMU returning noisy velocity and angular rate."""

    def __init__(self, v_noise=0.02, omega_noise=0.01, bias_v=0.0, bias_omega=0.0):
        self.v_noise = v_noise
        self.omega_noise = omega_noise
        self.bias_v = bias_v
        self.bias_omega = bias_omega

    def read(self, true_v, true_omega, rng=None):
        if rng is None:
            rng = np.random.RandomState()
        v = true_v + self.bias_v + rng.normal(0, self.v_noise)
        omega = true_omega + self.bias_omega + rng.normal(0, self.omega_noise)
        return v, omega

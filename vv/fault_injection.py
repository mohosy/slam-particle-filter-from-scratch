"""Fault injection wrappers for V&V testing."""

import numpy as np
from src.sensors import LiDAR, IMU


class FaultyLiDAR(LiDAR):
    """LiDAR with configurable fault injection."""

    def __init__(self, dropout_rate=0.0, noise_multiplier=1.0, **kwargs):
        super().__init__(**kwargs)
        self.dropout_rate = dropout_rate
        self.noise_multiplier = noise_multiplier
        self.noise_std *= noise_multiplier

    def scan(self, world, x, y, theta, rng=None):
        if rng is None:
            rng = np.random.RandomState()
        ranges = super().scan(world, x, y, theta, rng=rng)
        # apply dropout
        if self.dropout_rate > 0:
            mask = rng.random(len(ranges)) < self.dropout_rate
            ranges[mask] = self.max_range  # dropout → max range
        return ranges


class FaultyIMU(IMU):
    """IMU with configurable fault injection."""

    def __init__(self, time_skew_std=0.0, noise_multiplier=1.0, **kwargs):
        super().__init__(**kwargs)
        self.time_skew_std = time_skew_std
        self.v_noise *= noise_multiplier
        self.omega_noise *= noise_multiplier

    def read_with_skew(self, true_v, true_omega, dt, rng=None):
        """Return noisy IMU reading and skewed dt."""
        if rng is None:
            rng = np.random.RandomState()
        v, omega = self.read(true_v, true_omega, rng=rng)
        skewed_dt = dt + rng.normal(0, self.time_skew_std) if self.time_skew_std > 0 else dt
        skewed_dt = max(0.001, skewed_dt)
        return v, omega, skewed_dt

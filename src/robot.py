"""Differential-drive robot motion model."""

import numpy as np
from src.utils import wrap_angle


class Robot:
    """Simulated differential-drive robot."""

    def __init__(self, x=15.0, y=15.0, theta=0.0):
        self.x = x
        self.y = y
        self.theta = theta

    def move(self, v, omega, dt):
        """Move robot with linear velocity v and angular velocity omega."""
        if abs(omega) < 1e-6:
            self.x += v * np.cos(self.theta) * dt
            self.y += v * np.sin(self.theta) * dt
        else:
            self.x += v / omega * (np.sin(self.theta + omega * dt) - np.sin(self.theta))
            self.y += v / omega * (np.cos(self.theta) - np.cos(self.theta + omega * dt))
            self.theta = wrap_angle(self.theta + omega * dt)
        self.theta = wrap_angle(self.theta)

    @property
    def pose(self):
        return np.array([self.x, self.y, self.theta])

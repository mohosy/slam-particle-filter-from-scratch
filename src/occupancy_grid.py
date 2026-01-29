"""Log-odds Bayesian occupancy grid mapping."""

import numpy as np
from src.utils import bresenham, world_to_grid


class OccupancyGrid:
    """Log-odds occupancy grid."""

    def __init__(self, width=30.0, height=30.0, resolution=0.1):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin = (0.0, 0.0)
        self.grid_w = int(width / resolution)
        self.grid_h = int(height / resolution)
        self.log_odds = np.zeros((self.grid_w, self.grid_h), dtype=np.float32)
        self.l_occ = 0.85   # log-odds for occupied
        self.l_free = -0.40  # log-odds for free
        self.clamp_min = -5.0
        self.clamp_max = 5.0

    def update(self, x, y, theta, ranges, angles, max_range):
        """Update grid given a LiDAR scan from pose (x, y, theta)."""
        gx0, gy0 = world_to_grid(x, y, self.origin, self.resolution)

        for r, a in zip(ranges, angles):
            global_angle = theta + a
            if r >= max_range - 0.1:
                # max range — mark free along ray
                end_x = x + r * np.cos(global_angle)
                end_y = y + r * np.sin(global_angle)
                gx1, gy1 = world_to_grid(end_x, end_y, self.origin, self.resolution)
                cells = bresenham(gx0, gy0, gx1, gy1)
                for cx, cy in cells:
                    if 0 <= cx < self.grid_w and 0 <= cy < self.grid_h:
                        self.log_odds[cx, cy] += self.l_free
            else:
                # hit — mark free along ray, occupied at endpoint
                end_x = x + r * np.cos(global_angle)
                end_y = y + r * np.sin(global_angle)
                gx1, gy1 = world_to_grid(end_x, end_y, self.origin, self.resolution)
                cells = bresenham(gx0, gy0, gx1, gy1)
                for cx, cy in cells[:-1]:
                    if 0 <= cx < self.grid_w and 0 <= cy < self.grid_h:
                        self.log_odds[cx, cy] += self.l_free
                # last cell is occupied
                if 0 <= gx1 < self.grid_w and 0 <= gy1 < self.grid_h:
                    self.log_odds[gx1, gy1] += self.l_occ

        np.clip(self.log_odds, self.clamp_min, self.clamp_max, out=self.log_odds)

    def probability_map(self):
        """Return occupancy probabilities in [0, 1]."""
        return 1.0 - 1.0 / (1.0 + np.exp(self.log_odds))

    def binary_map(self, threshold=0.5):
        """Return binary occupied map."""
        return (self.probability_map() > threshold).astype(np.float32)

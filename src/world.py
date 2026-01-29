"""Procedural terrain generation and ray casting for LiDAR simulation."""

import numpy as np
from src.utils import bresenham, world_to_grid


class World:
    """2D occupancy world with procedural obstacles."""

    def __init__(self, width=30.0, height=30.0, resolution=0.1, seed=42):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin = (0.0, 0.0)
        self.grid_w = int(width / resolution)
        self.grid_h = int(height / resolution)
        # 0 = free, 1 = occupied
        self.grid = np.zeros((self.grid_w, self.grid_h), dtype=np.float32)
        self._generate(seed)

    def _generate(self, seed):
        rng = np.random.RandomState(seed)
        # boundary walls
        self.grid[0, :] = 1
        self.grid[-1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, -1] = 1

        # rocks (circles)
        for _ in range(12):
            cx = rng.uniform(3, self.width - 3)
            cy = rng.uniform(3, self.height - 3)
            r = rng.uniform(0.3, 1.2)
            self._fill_circle(cx, cy, r)

        # walls (line segments)
        for _ in range(5):
            x0 = rng.uniform(2, self.width - 2)
            y0 = rng.uniform(2, self.height - 2)
            angle = rng.uniform(0, np.pi)
            length = rng.uniform(1.5, 4.0)
            x1 = x0 + length * np.cos(angle)
            y1 = y0 + length * np.sin(angle)
            self._fill_line(x0, y0, x1, y1, thickness=0.2)

        # ditches (rectangles)
        for _ in range(3):
            x = rng.uniform(4, self.width - 6)
            y = rng.uniform(4, self.height - 6)
            w = rng.uniform(0.5, 2.0)
            h = rng.uniform(0.3, 0.6)
            self._fill_rect(x, y, w, h)

    def _fill_circle(self, cx, cy, r):
        gx0, gy0 = world_to_grid(cx - r, cy - r, self.origin, self.resolution)
        gx1, gy1 = world_to_grid(cx + r, cy + r, self.origin, self.resolution)
        for i in range(max(0, gx0), min(self.grid_w, gx1 + 1)):
            for j in range(max(0, gy0), min(self.grid_h, gy1 + 1)):
                wx = self.origin[0] + (i + 0.5) * self.resolution
                wy = self.origin[1] + (j + 0.5) * self.resolution
                if (wx - cx) ** 2 + (wy - cy) ** 2 <= r ** 2:
                    self.grid[i, j] = 1

    def _fill_line(self, x0, y0, x1, y1, thickness=0.2):
        steps = int(np.hypot(x1 - x0, y1 - y0) / self.resolution) + 1
        for s in range(steps + 1):
            t = s / max(steps, 1)
            cx = x0 + t * (x1 - x0)
            cy = y0 + t * (y1 - y0)
            self._fill_circle(cx, cy, thickness)

    def _fill_rect(self, x, y, w, h):
        gx0, gy0 = world_to_grid(x, y, self.origin, self.resolution)
        gx1, gy1 = world_to_grid(x + w, y + h, self.origin, self.resolution)
        gx0 = max(0, gx0)
        gy0 = max(0, gy0)
        gx1 = min(self.grid_w - 1, gx1)
        gy1 = min(self.grid_h - 1, gy1)
        self.grid[gx0:gx1 + 1, gy0:gy1 + 1] = 1

    def is_occupied(self, x, y):
        gx, gy = world_to_grid(x, y, self.origin, self.resolution)
        if 0 <= gx < self.grid_w and 0 <= gy < self.grid_h:
            return self.grid[gx, gy] > 0.5
        return True  # out of bounds = occupied

    def ray_cast(self, x, y, angle, max_range):
        """Cast a ray from (x,y) at angle, return distance to first hit."""
        gx0, gy0 = world_to_grid(x, y, self.origin, self.resolution)
        ex = x + max_range * np.cos(angle)
        ey = y + max_range * np.sin(angle)
        gx1, gy1 = world_to_grid(ex, ey, self.origin, self.resolution)

        cells = bresenham(gx0, gy0, gx1, gy1)
        for cx, cy in cells[1:]:  # skip origin cell
            if cx < 0 or cx >= self.grid_w or cy < 0 or cy >= self.grid_h:
                break
            if self.grid[cx, cy] > 0.5:
                wx = self.origin[0] + (cx + 0.5) * self.resolution
                wy = self.origin[1] + (cy + 0.5) * self.resolution
                return np.hypot(wx - x, wy - y)
        return max_range

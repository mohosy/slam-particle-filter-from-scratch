"""Utility functions: angle wrapping, Bresenham line, coordinate transforms."""

import numpy as np


def wrap_angle(angle):
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def bresenham(x0, y0, x1, y1):
    """Bresenham's line algorithm. Returns list of (x, y) grid cells."""
    cells = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return cells


def world_to_grid(x, y, origin, resolution):
    """Convert world coordinates to grid indices."""
    gx = int((x - origin[0]) / resolution)
    gy = int((y - origin[1]) / resolution)
    return gx, gy


def grid_to_world(gx, gy, origin, resolution):
    """Convert grid indices to world coordinates (cell center)."""
    x = origin[0] + (gx + 0.5) * resolution
    y = origin[1] + (gy + 0.5) * resolution
    return x, y

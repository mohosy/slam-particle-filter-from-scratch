"""SLAM orchestrator: fuses particle filter localization with occupancy grid mapping."""

import numpy as np
from src.particle_filter import ParticleFilter
from src.occupancy_grid import OccupancyGrid
from src.sensors import LiDAR, IMU


class SLAM:
    """Particle filter SLAM system."""

    def __init__(self, world, num_particles=300, grid_resolution=0.1):
        self.world = world
        self.lidar = LiDAR()
        self.imu = IMU()
        self.pf = ParticleFilter(num_particles=num_particles)
        self.grid = OccupancyGrid(
            width=world.width, height=world.height, resolution=grid_resolution
        )
        self.rng = np.random.RandomState(0)
        self.history_true = []
        self.history_est = []
        self.errors = []

    def initialize(self, x, y, theta):
        """Initialize particle filter around starting pose."""
        self.pf.initialize_around(x, y, theta, spread=0.5)

    def step(self, robot, v, omega, dt):
        """One SLAM step: predict, sense, update, map."""
        # ground truth
        true_pose = robot.pose.copy()
        self.history_true.append(true_pose)

        # IMU prediction
        v_noisy, omega_noisy = self.imu.read(v, omega, rng=self.rng)
        self.pf.predict(v_noisy, omega_noisy, dt)

        # LiDAR scan from true pose
        scan = self.lidar.scan(
            self.world, true_pose[0], true_pose[1], true_pose[2], rng=self.rng
        )

        # particle filter update
        self.pf.update(scan, self.world, self.lidar)
        self.pf.resample()

        # estimated pose
        est = self.pf.estimate()
        self.history_est.append(est)

        # position error
        err = np.hypot(est[0] - true_pose[0], est[1] - true_pose[1])
        self.errors.append(err)

        # update occupancy grid using estimated pose
        self.grid.update(
            est[0], est[1], est[2],
            scan, self.lidar.angles, self.lidar.max_range
        )

        return est, scan

    def rmse(self):
        """Root mean square position error."""
        return np.sqrt(np.mean(np.array(self.errors) ** 2))

    def map_accuracy(self):
        """Compare estimated map to ground truth world grid."""
        est_binary = self.grid.binary_map(threshold=0.5)
        gt = self.world.grid
        # only compare cells that have been observed (non-zero log odds)
        observed = np.abs(self.grid.log_odds) > 0.1
        if np.sum(observed) == 0:
            return 0.0
        matches = np.sum((est_binary[observed] > 0.5) == (gt[observed] > 0.5))
        return float(matches) / float(np.sum(observed))

"""Monte Carlo Localization via Particle Filter."""

import numpy as np
from src.utils import wrap_angle


class ParticleFilter:
    """Particle filter for robot localization."""

    def __init__(self, num_particles=300, x_range=(0, 30), y_range=(0, 30),
                 motion_noise=(0.05, 0.05, 0.02)):
        self.N = num_particles
        self.motion_noise = motion_noise  # (x_std, y_std, theta_std)
        self.particles = np.zeros((self.N, 3))
        self.weights = np.ones(self.N) / self.N
        # initialize around center
        self.particles[:, 0] = np.random.uniform(x_range[0], x_range[1], self.N)
        self.particles[:, 1] = np.random.uniform(y_range[0], y_range[1], self.N)
        self.particles[:, 2] = np.random.uniform(-np.pi, np.pi, self.N)

    def initialize_around(self, x, y, theta, spread=1.0):
        """Initialize particles around a known pose."""
        self.particles[:, 0] = x + np.random.normal(0, spread, self.N)
        self.particles[:, 1] = y + np.random.normal(0, spread, self.N)
        self.particles[:, 2] = theta + np.random.normal(0, 0.2, self.N)
        self.particles[:, 2] = np.array([wrap_angle(a) for a in self.particles[:, 2]])
        self.weights[:] = 1.0 / self.N

    def predict(self, v, omega, dt):
        """Propagate particles with noisy motion model."""
        n = self.N
        noisy_v = v + np.random.normal(0, self.motion_noise[0], n)
        noisy_omega = omega + np.random.normal(0, self.motion_noise[2], n)

        theta = self.particles[:, 2]
        small_omega = np.abs(noisy_omega) < 1e-6

        # straight motion
        self.particles[small_omega, 0] += noisy_v[small_omega] * np.cos(theta[small_omega]) * dt
        self.particles[small_omega, 1] += noisy_v[small_omega] * np.sin(theta[small_omega]) * dt

        # curved motion
        curved = ~small_omega
        r = noisy_v[curved] / noisy_omega[curved]
        new_theta = theta[curved] + noisy_omega[curved] * dt
        self.particles[curved, 0] += r * (np.sin(new_theta) - np.sin(theta[curved]))
        self.particles[curved, 1] += r * (np.cos(theta[curved]) - np.cos(new_theta))

        self.particles[:, 2] += noisy_omega * dt
        # add position noise
        self.particles[:, 0] += np.random.normal(0, self.motion_noise[1], n)
        self.particles[:, 1] += np.random.normal(0, self.motion_noise[1], n)
        self.particles[:, 2] = np.array([wrap_angle(a) for a in self.particles[:, 2]])

    def update(self, scan, world, lidar):
        """Update weights based on scan likelihood."""
        sigma = 0.5
        for i in range(self.N):
            px, py, ptheta = self.particles[i]
            expected = np.array([
                world.ray_cast(px, py, wrap_angle(ptheta + a), lidar.max_range)
                for a in lidar.angles
            ])
            diff = scan - expected
            log_likelihood = -0.5 * np.sum(diff ** 2) / (sigma ** 2)
            self.weights[i] = np.exp(log_likelihood)

        # normalize
        w_sum = np.sum(self.weights)
        if w_sum < 1e-300:
            self.weights[:] = 1.0 / self.N
        else:
            self.weights /= w_sum

    def n_eff(self):
        """Effective particle count."""
        return 1.0 / np.sum(self.weights ** 2)

    def resample(self, threshold_ratio=0.5):
        """Low-variance systematic resampling if N_eff drops."""
        if self.n_eff() < threshold_ratio * self.N:
            self._low_variance_resample()

    def _low_variance_resample(self):
        cumsum = np.cumsum(self.weights)
        r = np.random.uniform(0, 1.0 / self.N)
        new_particles = np.zeros_like(self.particles)
        idx = 0
        for i in range(self.N):
            u = r + i / self.N
            while u > cumsum[idx]:
                idx += 1
                if idx >= self.N:
                    idx = self.N - 1
                    break
            new_particles[i] = self.particles[idx]
        self.particles = new_particles
        self.weights[:] = 1.0 / self.N

    def estimate(self):
        """Weighted mean pose estimate."""
        x = np.average(self.particles[:, 0], weights=self.weights)
        y = np.average(self.particles[:, 1], weights=self.weights)
        # circular mean for angle
        sin_sum = np.average(np.sin(self.particles[:, 2]), weights=self.weights)
        cos_sum = np.average(np.cos(self.particles[:, 2]), weights=self.weights)
        theta = np.arctan2(sin_sum, cos_sum)
        return np.array([x, y, theta])

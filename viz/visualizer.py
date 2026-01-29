"""3-panel matplotlib visualization for SLAM."""

import numpy as np
import matplotlib.pyplot as plt
import os


def visualize_slam(slam, save_path=None):
    """Create 3-panel SLAM visualization."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    true_poses = np.array(slam.history_true)
    est_poses = np.array(slam.history_est)

    # Panel 1: Particles + paths on world
    ax = axes[0]
    ax.set_title("Particles & Trajectory")
    ax.imshow(slam.world.grid.T, origin='lower', cmap='Greys',
              extent=[0, slam.world.width, 0, slam.world.height], alpha=0.5)
    ax.scatter(slam.pf.particles[:, 0], slam.pf.particles[:, 1],
               s=1, c='blue', alpha=0.3, label='Particles')
    ax.plot(true_poses[:, 0], true_poses[:, 1], 'g-', linewidth=2, label='True path')
    ax.plot(est_poses[:, 0], est_poses[:, 1], 'r--', linewidth=1.5, label='Estimated path')
    ax.legend(fontsize=8)
    ax.set_xlim(0, slam.world.width)
    ax.set_ylim(0, slam.world.height)
    ax.set_aspect('equal')

    # Panel 2: Occupancy grid
    ax = axes[1]
    ax.set_title("Occupancy Grid Map")
    prob_map = slam.grid.probability_map()
    ax.imshow(prob_map.T, origin='lower', cmap='Greys',
              extent=[0, slam.grid.width, 0, slam.grid.height], vmin=0, vmax=1)
    ax.plot(est_poses[:, 0], est_poses[:, 1], 'r--', linewidth=1, alpha=0.7)
    ax.set_xlim(0, slam.grid.width)
    ax.set_ylim(0, slam.grid.height)
    ax.set_aspect('equal')

    # Panel 3: Error over time
    ax = axes[2]
    ax.set_title("Position Error Over Time")
    ax.plot(slam.errors, 'b-', linewidth=1)
    ax.axhline(y=np.mean(slam.errors), color='r', linestyle='--',
               label=f'Mean: {np.mean(slam.errors):.3f}m')
    ax.set_xlabel("Step")
    ax.set_ylabel("Error (m)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    plt.show()

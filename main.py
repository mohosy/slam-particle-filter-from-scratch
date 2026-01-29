"""SLAM demo: particle filter localization + occupancy grid mapping."""

import numpy as np
from src.world import World
from src.robot import Robot
from src.slam import SLAM
from viz.visualizer import visualize_slam


def slalom_trajectory(num_steps=200, dt=0.1):
    """Generate slalom (sinusoidal) velocity commands."""
    commands = []
    for i in range(num_steps):
        v = 0.8
        omega = 1.2 * np.sin(2 * np.pi * i / 80)
        commands.append((v, omega, dt))
    return commands


def main():
    print("=" * 60)
    print("  Particle Filter SLAM — GPS-Denied Localization Demo")
    print("=" * 60)

    world = World(width=30, height=30, resolution=0.1, seed=42)
    robot = Robot(x=15.0, y=15.0, theta=0.0)
    slam = SLAM(world, num_particles=300, grid_resolution=0.1)
    slam.initialize(robot.x, robot.y, robot.theta)

    commands = slalom_trajectory(num_steps=200, dt=0.1)

    print(f"\nRunning {len(commands)} steps with 300 particles...")
    for i, (v, omega, dt) in enumerate(commands):
        robot.move(v, omega, dt)
        slam.step(robot, v, omega, dt)
        if (i + 1) % 50 == 0:
            print(f"  Step {i+1}/{len(commands)} | "
                  f"RMSE: {slam.rmse():.3f}m | "
                  f"Map acc: {slam.map_accuracy():.1%}")

    print(f"\n{'='*40}")
    print(f"  Final RMSE:         {slam.rmse():.3f} m")
    print(f"  Final Map Accuracy: {slam.map_accuracy():.1%}")
    print(f"  N_eff:              {slam.pf.n_eff():.0f} / {slam.pf.N}")
    print(f"{'='*40}")

    visualize_slam(slam, save_path="output/slam_demo.png")


if __name__ == "__main__":
    main()

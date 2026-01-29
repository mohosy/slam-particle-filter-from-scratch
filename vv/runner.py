"""V&V test runner: executes scenarios and produces pass/fail report."""

import numpy as np
from src.world import World
from src.robot import Robot
from src.slam import SLAM
from vv.fault_injection import FaultyLiDAR, FaultyIMU
from vv.scenarios import SCENARIOS
from vv.metrics import rmse_position, rmse_heading, map_accuracy, convergence_step, effective_particle_ratio


def _slalom_commands(num_steps, dt=0.1):
    commands = []
    for i in range(num_steps):
        v = 0.8
        omega = 1.2 * np.sin(2 * np.pi * i / 80)
        commands.append((v, omega, dt))
    return commands


def run_scenario(name, config):
    """Run a single V&V scenario, return results dict."""
    world = config["world_fn"]()
    sx, sy, stheta = config["start"]
    robot = Robot(x=sx, y=sy, theta=stheta)
    slam = SLAM(world, num_particles=config["num_particles"])
    slam.initialize(sx, sy, stheta)

    # apply faults
    faults = config.get("faults", {})
    if "lidar_dropout" in faults or "lidar_noise_mult" in faults:
        slam.lidar = FaultyLiDAR(
            dropout_rate=faults.get("lidar_dropout", 0.0),
            noise_multiplier=faults.get("lidar_noise_mult", 1.0),
        )
    if "time_skew_std" in faults:
        slam.imu = FaultyIMU(time_skew_std=faults["time_skew_std"])

    commands = _slalom_commands(config["num_steps"])

    for v, omega, dt in commands:
        # apply time skew if faulty IMU
        if isinstance(slam.imu, FaultyIMU) and slam.imu.time_skew_std > 0:
            _, _, skewed_dt = slam.imu.read_with_skew(v, omega, dt, rng=slam.rng)
            robot.move(v, omega, dt)  # true motion uses real dt
            slam.step(robot, v, omega, skewed_dt)
        else:
            robot.move(v, omega, dt)
            slam.step(robot, v, omega, dt)

    rmse = rmse_position(slam.history_true, slam.history_est)
    heading_rmse = rmse_heading(slam.history_true, slam.history_est)
    macc = map_accuracy(
        slam.grid.binary_map(), world.grid, slam.grid.log_odds
    )
    conv = convergence_step(slam.errors)
    eff_ratio = effective_particle_ratio(slam.pf)

    rmse_pass = rmse <= config["rmse_threshold"]
    map_pass = macc >= config["map_accuracy_threshold"]

    return {
        "name": name,
        "rmse": rmse,
        "heading_rmse": heading_rmse,
        "map_accuracy": macc,
        "convergence_step": conv,
        "n_eff_ratio": eff_ratio,
        "rmse_threshold": config["rmse_threshold"],
        "map_threshold": config["map_accuracy_threshold"],
        "rmse_pass": rmse_pass,
        "map_pass": map_pass,
        "overall_pass": rmse_pass and map_pass,
    }


def run_all():
    """Run all V&V scenarios and return results."""
    results = []
    for name, config in SCENARIOS.items():
        print(f"  Running: {name}...", end=" ", flush=True)
        r = run_scenario(name, config)
        status = "PASS" if r["overall_pass"] else "FAIL"
        print(f"{status}")
        results.append(r)
    return results


def print_report(results):
    """Print formatted V&V report table."""
    print("\n" + "=" * 90)
    print("  V&V SCENARIO REPORT")
    print("=" * 90)
    header = f"{'Scenario':<22} {'RMSE':>6} {'Thresh':>7} {'MapAcc':>7} {'Thresh':>7} {'Conv':>5} {'Neff%':>6} {'Result':>8}"
    print(header)
    print("-" * 90)
    for r in results:
        conv_str = str(r["convergence_step"]) if r["convergence_step"] >= 0 else "N/A"
        status = "PASS" if r["overall_pass"] else "FAIL"
        print(f"{r['name']:<22} {r['rmse']:>6.3f} {r['rmse_threshold']:>7.1f} "
              f"{r['map_accuracy']:>6.1%} {r['map_threshold']:>7.0%} "
              f"{conv_str:>5} {r['n_eff_ratio']:>5.1%} {status:>8}")
    print("=" * 90)
    total_pass = sum(1 for r in results if r["overall_pass"])
    print(f"  {total_pass}/{len(results)} scenarios passed")
    print()

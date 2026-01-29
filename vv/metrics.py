"""V&V metrics: RMSE, map accuracy, convergence, effective particle ratio."""

import numpy as np


def rmse_position(true_poses, est_poses):
    """RMSE of position (x, y) over trajectory."""
    true = np.array(true_poses)
    est = np.array(est_poses)
    errors = np.hypot(true[:, 0] - est[:, 0], true[:, 1] - est[:, 1])
    return np.sqrt(np.mean(errors ** 2))


def rmse_heading(true_poses, est_poses):
    """RMSE of heading angle."""
    true = np.array(true_poses)
    est = np.array(est_poses)
    diffs = np.abs(true[:, 2] - est[:, 2])
    diffs = np.minimum(diffs, 2 * np.pi - diffs)
    return np.sqrt(np.mean(diffs ** 2))


def map_accuracy(estimated_grid, ground_truth_grid, log_odds, min_confidence=0.1):
    """Fraction of observed cells matching ground truth."""
    observed = np.abs(log_odds) > min_confidence
    if np.sum(observed) == 0:
        return 0.0
    est_occ = estimated_grid[observed] > 0.5
    gt_occ = ground_truth_grid[observed] > 0.5
    return float(np.sum(est_occ == gt_occ)) / float(np.sum(observed))


def convergence_step(errors, threshold=0.3):
    """First step where error stays below threshold for 10+ consecutive steps."""
    count = 0
    for i, e in enumerate(errors):
        if e < threshold:
            count += 1
            if count >= 10:
                return i - 9
        else:
            count = 0
    return -1  # never converged


def effective_particle_ratio(pf):
    """N_eff / N ratio."""
    return pf.n_eff() / pf.N

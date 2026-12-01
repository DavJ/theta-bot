"""Offline five-day forecasts from matured historical forecast errors."""
import numpy as np

from spot_bot.research.trajectory_filters import HORIZON, transition

BANK_SIZE = 252
MIN_BANK = 126
MEMBERS = 51


def centers_from_states(states, levels):
    """Five deterministic cumulative log returns at each filtered origin."""
    centers = []
    for _ in range(HORIZON):
        states = transition(states)
        centers.append(states[:, 0] - levels)
    return np.column_stack(centers)


def historical_paths(levels, centers, scales):
    """Inputs end at today's close. Return complete equally weighted paths."""
    levels = np.asarray(levels)[-(BANK_SIZE + HORIZON):]
    centers = np.asarray(centers)[-(BANK_SIZE + HORIZON):]
    scales = np.asarray(scales)[-(BANK_SIZE + HORIZON):]
    if (len(levels) < MIN_BANK + HORIZON or centers.shape != (len(levels), HORIZON)
            or scales.shape != levels.shape or not np.isfinite(levels).all()
            or not np.isfinite(centers).all() or not np.isfinite(scales).all() or (scales <= 0).any()):
        raise ValueError("Aligned finite centers, positive scales and matured history required")
    windows = np.lib.stride_tricks.sliding_window_view(levels, HORIZON + 1)
    realized = windows[:, 1:] - windows[:, :1]
    bank = (realized - centers[:-HORIZON]) / scales[:-HORIZON, None]
    bank -= bank.mean(axis=0)
    ordered = np.argsort(bank[:, -1], kind="stable")
    ranks = ((np.arange(MEMBERS) + .5) * len(bank) / MEMBERS).astype(int)
    return centers[-1] + scales[-1] * bank[ordered[ranks]]


def risk_multiplier(risk):
    """Compare today's known risk with the distribution ending yesterday."""
    threshold = risk.shift(1).rolling(BANK_SIZE, min_periods=MIN_BANK).quantile(.8)
    return 1. - .5 * risk.gt(threshold).astype(float)

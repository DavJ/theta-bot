"""Finite-horizon singular-vector sampling of initial uncertainty only."""
import numpy as np
from scipy.special import ndtri

from spot_bot.research.trajectory_filters import HORIZON, process_sd, propagate_paths, transition, volatility


def sensitivity(state, cov):
    """Tangent forecast in whitened initial coordinates and process variance budget."""
    n = len(state)
    root = np.linalg.cholesky(cov)
    tangent = root.copy()
    future_cov = np.zeros_like(cov)
    readout = []
    center = state.copy()
    steps = np.eye(n)*1e-5
    scale = volatility(state)
    for k in range(1, HORIZON+1):
        jac = ((transition(center + steps) - transition(center - steps))/(2e-5)).T
        tangent = jac @ tangent
        future_cov = jac @ future_cov @ jac.T + np.diag(process_sd(center)**2)
        readout.append(tangent[0] / (scale*np.sqrt(k)))
        center = transition(center)
    initial = tangent[0] @ tangent[0]
    return np.array(readout), initial/(initial + future_cov[0, 0])


def leading_axis(matrix):
    axis = np.linalg.svd(matrix, full_matrices=False)[2][0]
    # SVD sign is arbitrary; fix it for reproducible paired experiments.
    return axis if axis[np.argmax(abs(axis))] >= 0 else -axis


def initial_designs(state, cov, raw, rng):
    n = len(raw)
    if n < 3 or n % 2 == 0:
        raise ValueError("An odd ensemble of at least three members is required")
    root = np.linalg.cholesky(cov)
    readout, initial_share = sensitivity(state, cov)
    # Express current level and trend in one-day vol units, other states dimensionless.
    units = np.ones(len(state))
    units[:2] = volatility(state)
    half = n//2
    positives = ndtri((np.arange(half+1, n)+.5)/n)
    rng.shuffle(positives)
    base = raw[:half]
    def paired(z):
        return np.vstack([z, -z, np.zeros(len(state))])
    offsets = {"iid": raw, "paired": paired(base)}
    for name, matrix in (("pca", root / units[:, None]), ("sv", readout)):
        axis = leading_axis(matrix)
        projection = base @ axis
        target = np.copysign(positives, projection)
        z = base + (target - projection)[:, None] * axis
        offsets[name] = paired(z)
    return {key: state + z @ root.T for key, z in offsets.items()}, initial_share


def forecast_designs(state, cov, origin_level, seed, count=51):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((count, HORIZON+1, 5))[..., :len(state)]
    designs, share = initial_designs(state, cov, noise[:, 0], rng)
    paths = {name: propagate_paths(samples, noise[:, 1:], origin_level)
             for name, samples in designs.items()}
    return paths, share

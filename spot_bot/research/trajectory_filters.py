"""Experimental daily FilterPy state models and positive predictive paths."""
from contextlib import contextmanager, nullcontext
from threading import Lock

import numpy as np
import pandas as pd
from filterpy.kalman import EnsembleKalmanFilter, MerweScaledSigmaPoints, UnscentedKalmanFilter
from scipy.spatial.distance import pdist

from theta_basis_4d import jacobi_theta_basis
from theta_transform import theta_transform

SEED = 20261130
HORIZON = 5
WINDOW = 20
SIZES = (17, 33, 51, 101, 201)
ANGLE = 2*np.pi/WINDOW
ROTATION = np.array([[np.cos(ANGLE), -np.sin(ANGLE)], [np.sin(ANGLE), np.cos(ANGLE)]])
FILTER_LOCK = Lock()


@contextmanager
def filter_random_stream(seed):
    # FilterPy 1.4.5 EnKF uses numpy.random. Run in an isolated replay process.
    with FILTER_LOCK:
        previous = np.random.get_state()
        try:
            np.random.seed(seed)
            yield
        finally:
            np.random.set_state(previous)


def observations(close, theta):
    if (not isinstance(close.index, pd.DatetimeIndex) or close.index.tz is None
            or not close.index.to_series().diff().dropna().eq(pd.Timedelta("1D")).all()
            or not np.isfinite(close).all() or (close <= 0).any()):
        raise ValueError("Complete daily prices with timezone required")
    level = np.log(close)
    ret = level.diff()
    vol = ret.pow(2).rolling(WINDOW).mean().pow(.5).clip(lower=.0001)
    frame = pd.DataFrame({"level": level, "log_vol": np.log(vol)})
    if theta and len(close) > WINDOW:
        time = 2 * (np.arange(WINDOW) - WINDOW + 1) / WINDOW
        mode = jacobi_theta_basis(1, time, q=.5) / np.sqrt(WINDOW)
        windows = np.lib.stride_tricks.sliding_window_view(ret.to_numpy()[1:], WINDOW)
        coeff = theta_transform(windows.T, mode[:, None])[0]
        coeff /= np.sqrt(WINDOW) * vol.iloc[WINDOW:].to_numpy()
        frame[["real", "imag"]] = np.nan
        frame.iloc[WINDOW:, -2:] = np.column_stack([coeff.real, coeff.imag])
    return frame.dropna()


def volatility(state):
    return np.exp(np.clip(state[..., 2], np.log(.0001), np.log(.8)))


def transition(state, dt=1):
    """Daily conditional mean, vectorized over paths."""
    result = state.copy()
    drift = state[..., 1]
    if state.shape[-1] == 5:
        rotated = state[..., 3:] @ ROTATION.T
        result[..., 3:] = .85 * rotated
        drift = drift + .1 * volatility(state) * np.tanh(rotated[..., 0])
    result[..., 0] += drift
    result[..., 1] *= .95
    result[..., 2] = .97 * state[..., 2] + .03 * np.log(.025)
    return result


def process_sd(state):
    sigma = volatility(state)
    sd = np.empty_like(state)
    sd[..., 0] = sigma
    sd[..., 1] = .03 * sigma
    sd[..., 2] = .10
    sd[..., 3:] = .15
    return sd


def measure(x):
    return np.delete(x, 1)


def check_covariance(matrix):
    symmetric = (matrix + matrix.T) / 2
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, atol=1e-10):
        raise ValueError("Non-finite or asymmetric posterior covariance")
    np.linalg.cholesky(symmetric)
    return symmetric


def posteriors(close, *, kind, theta, seed):
    obs = observations(close, theta)
    if obs.empty or kind not in {"ukf", "enkf"}:
        raise ValueError("A supported filter and a full warmup window are required")
    x = np.insert(obs.iloc[0].to_numpy(), 1, 0.)
    p = np.diag(process_sd(x)**2)
    n = len(x)
    results = [(obs.index[0], x.copy(), p.copy())]
    with filter_random_stream(seed) if kind == "enkf" else nullcontext():
        if kind == "ukf":
            points = MerweScaledSigmaPoints(n, alpha=.65, beta=2., kappa=0.)
            filt = UnscentedKalmanFilter(n, n-1, 1., measure, transition, points)
            filt.x, filt.P = x, p
        else:
            filt = EnsembleKalmanFilter(x, p, n-1, 1., 51, measure, transition)
        for date, row in zip(obs.index[1:], obs.to_numpy()[1:]):
            filt.Q = np.diag(process_sd(filt.x)**2)
            filt.R = np.diag([.0005**2, .20**2] + ([.15**2] * 2 if theta else []))
            filt.predict()
            if kind == "ukf":
                # Project the full predicted covariance including additive Q.
                filt.compute_process_sigmas(0, fx=lambda state, dt: state)
            filt.update(row)
            results.append((date, filt.x.copy(), check_covariance(filt.P)))
    return results


def simulate_paths(state, cov, origin_level, count, seed):
    """Nested IID paths with aligned random channels across the Theta ablation."""
    noise = np.random.default_rng(seed).standard_normal((count, HORIZON+1, 5))[..., :len(state)]
    samples = state + noise[:, 0] @ np.linalg.cholesky(cov).T
    return propagate_paths(samples, noise[:, 1:], origin_level)


def propagate_paths(samples, innovations, origin_level):
    """Evolve an initial ensemble with externally paired daily standard normals."""
    paths = np.empty((len(samples), HORIZON))
    for i in range(HORIZON):
        samples = transition(samples) + innovations[:, i] * process_sd(samples)
        paths[:, i] = samples[:, 0] - origin_level
    return paths


def trajectory_entropy(paths, sigma, weights=None, widths=(1, 2, 5), deltas=(.5, 1., 2.)):
    """Gaussian collision entropy profile in nats, including diagonal mass."""
    paths = np.asarray(paths, dtype=float)
    if (paths.ndim != 2 or min(paths.shape) < 1 or not np.isfinite(paths).all()
            or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("Finite paths and positive origin volatility required")
    n, horizon = paths.shape
    w = np.full(n, 1/n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or (w <= 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError("Normalized positive path probabilities required")
    w = w / w.sum()
    normalized = paths / (sigma * np.sqrt(np.arange(1, horizon + 1)))
    if weights is not None:
        i, j = np.triu_indices(n, 1)
        pair_weights = w[i] * w[j]
    values = []
    for width in widths:
        if not isinstance(width, int) or not 1 <= width <= horizon:
            raise ValueError("Invalid temporal scale")
        starts = np.arange(0, horizon, width)
        lengths = np.diff(np.append(starts, horizon))
        pooled = np.add.reduceat(normalized, starts, axis=1) / np.sqrt(lengths*horizon)
        distances = pdist(pooled, metric="sqeuclidean")
        for delta in deltas:
            if not np.isfinite(delta) or delta <= 0:
                raise ValueError("Positive kernel bandwidth required")
            similarity = np.exp(-distances/(2*delta**2))
            off = similarity.sum()/n**2 if weights is None else pair_weights @ similarity
            values.append(-np.log(min(1., w @ w + 2*off)))
    return np.asarray(values).reshape(len(widths), len(deltas))


def describe(paths, sigma):
    terminal = paths[:, -1]
    lo95, lo80, hi80, hi95 = np.quantile(terminal, [.025, .1, .9, .975])
    increments = np.diff(paths, axis=1, prepend=0.)
    profile = trajectory_entropy(paths, sigma)
    return dict(mean=terminal.mean(), p_gain=np.mean(terminal > np.log1p(.0032)),
                lo80=lo80, hi80=hi80, lo95=lo95, hi95=hi95,
                rms=np.sqrt(np.mean(increments**2)), entropy=profile.mean(),
                fine_entropy=profile[0].mean(), pooled_entropy=profile[-1].mean())


def conviction(frame, use_entropy):
    penalty = .08 * (1 - np.exp(-frame.entropy)) if use_entropy else 0.
    return ((frame.p_gain - .52 - penalty)/.23).clip(0, 1) / (1 + penalty)

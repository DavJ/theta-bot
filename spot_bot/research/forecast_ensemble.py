"""One-day predictive ensembles from causal point forecasts and matured errors.

An ensemble of expected returns is not a predictive distribution of returns.
The control is reported separately and never inserted into probability counts.
All members below are log returns; exp(member) times today's close is a price.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd


METHODS = ("agreement_only", "source_residual", "fusion_residual", "historical_returns")


@dataclass(frozen=True)
class EnsembleConfig:
    members: int = 50
    residual_days: int = 60
    seed: int = 20261129

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.members, self.residual_days, self.seed))
                or self.members < 2 or self.residual_days < 2 or self.seed < 0):
            raise ValueError("Integer member count/history >= 2 and nonnegative seed required")


@dataclass
class EnsembleResult:
    members: dict[str, pd.DataFrame]
    control: pd.DataFrame
    history_count: pd.Series
    last_observation: pd.Series


def predictive_ensembles(forecasts: pd.DataFrame, close: pd.Series, sources: tuple[str, ...],
                        config=EnsembleConfig(), *, fused="fused_return") -> EnsembleResult:
    """Input rows issued at t target close(t+1)/close(t)-1.

    At t, close(t) and all inputs up to t must be available. Leading or
    intermittent NaN forecasts are allowed, but never infinite forecasts.
    A missing day is rejected, rather than interpreted as a one-day outcome.
    """
    index = close.index
    if (not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC"
            or not index.equals(index.normalize())
            or not index.equals(forecasts.index) or not index.is_unique
            or not index.is_monotonic_increasing or forecasts.columns.duplicated().any()
            or not index.to_series().diff().dropna().eq(pd.Timedelta("1D")).all()
            or not np.isfinite(close).all() or (close <= 0).any()
            or not sources or len(set(sources)) != len(sources) or fused in sources
            or any(c not in forecasts for c in (*sources, fused))
            or config.members % len(sources)):
        raise ValueError("Matching consecutive daily timestamps, valid columns/prices and balanced members required")
    raw = forecasts.loc[:, [*sources, fused]].to_numpy(dtype=float)
    if np.isinf(raw).any() or (raw <= -1).any():
        raise ValueError("Forecasts must be finite or NaN and greater than -100%")
    logs = np.log1p(raw)
    observed = np.log(close).diff().to_numpy()
    shape = (len(index), config.members)
    samples = {method: np.full(shape, np.nan) for method in METHODS}
    controls = np.full((len(index), len(METHODS)), np.nan)
    counts = np.zeros(len(index), dtype=int)
    latest = pd.Series(pd.NaT, index=index, dtype=index.dtype, name="last_observation")
    bank = deque()
    for i, timestamp in enumerate(index):
        if i and np.isfinite(logs[i - 1]).all():
            bank.append((i, observed[i], observed[i] - logs[i - 1]))
        while bank and bank[0][0] <= i - config.residual_days:
            bank.popleft()
        counts[i] = len(bank)
        if len(bank) < config.residual_days or not np.isfinite(logs[i]).all():
            continue
        # UTC epoch day, independent of dataframe length and row position.
        day = timestamp.value // pd.Timedelta("1D").value
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, int(day)]))
        dates = rng.integers(len(bank), size=config.members)
        models = np.arange(config.members) % len(sources)
        rng.shuffle(models)
        innovations = np.stack([entry[2] for entry in bank])
        past_returns = np.array([entry[1] for entry in bank])
        samples["agreement_only"][i] = logs[i, models]
        samples["source_residual"][i] = logs[i, models] + innovations[dates, models]
        samples["fusion_residual"][i] = logs[i, -1] + innovations[dates, -1]
        samples["historical_returns"][i] = past_returns[dates]
        controls[i] = (logs[i, :-1].mean(), logs[i, :-1].mean(), logs[i, -1], past_returns.mean())
        latest.iloc[i] = index[bank[-1][0]]
    columns = [f"member_{i:02d}" for i in range(config.members)]
    return EnsembleResult(
        {k: pd.DataFrame(v, index=index, columns=columns) for k, v in samples.items()},
        pd.DataFrame(controls, index=index, columns=METHODS),
        pd.Series(counts, index=index, name="history_count"), latest,
    )


def score_members(members: pd.DataFrame, outcome: pd.Series, *, cost=0.0032) -> pd.DataFrame:
    """Per-origin proper scores, interval diagnostics and growth probabilities.

    CRPS here scores the actual empirical predictive CDF (not the distinct
    fair-ensemble estimator of a latent continuous-distribution CRPS).
    """
    if not members.index.equals(outcome.index) or not np.isfinite(cost) or cost < 0:
        raise ValueError("Matching indices and finite nonnegative cost required")
    x, y = members.to_numpy(dtype=float), outcome.to_numpy(dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("At least two members required")
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x, y = x[valid], y[valid]
    ordered = np.sort(x, axis=1)
    n = x.shape[1]
    pair_term = ordered @ (2 * np.arange(1, n + 1) - n - 1) / n ** 2
    mean = x.mean(axis=1)
    p = (x > 0).mean(axis=1)
    p_cost = (x > np.log1p(cost)).mean(axis=1)
    low80, high80, low95, high95 = np.quantile(x, [.1, .9, .025, .975], axis=1)
    return pd.DataFrame({
        "outcome": y, "mean": mean, "variance": x.var(axis=1),
        "crps": np.abs(x - y[:, None]).mean(axis=1) - pair_term,
        "squared_error": (mean - y) ** 2,
        "p_up": p, "brier_up": (p - (y > 0)) ** 2,
        "p_above_cost": p_cost,
        "brier_above_cost": (p_cost - (y > np.log1p(cost))) ** 2,
        "coverage80": (y >= low80) & (y <= high80), "width80": high80 - low80,
        "coverage95": (y >= low95) & (y <= high95), "width95": high95 - low95,
        "q10": low80, "q90": high80,
    }, index=members.index[valid])


def summarize_scores(scores: pd.DataFrame) -> dict:
    if scores.empty:
        return {"observations": 0}
    result = {"observations": len(scores), "first_origin": str(scores.index[0]),
              "last_origin": str(scores.index[-1])}
    for column in ("crps", "squared_error", "brier_up", "brier_above_cost",
                   "coverage80", "coverage95", "width80", "width95"):
        result[column] = float(scores[column].mean())
    mse = scores.squared_error.mean()
    result["spread_rmse_ratio"] = float(np.sqrt(scores.variance.mean() / mse)) if mse > 0 else None
    result["reliability_up"] = []
    for i in range(5):
        subset = scores.loc[(scores.p_up >= i / 5) & ((scores.p_up < (i + 1) / 5) if i < 4 else (scores.p_up <= 1))]
        result["reliability_up"].append({
            "lower": i / 5, "upper": (i + 1) / 5, "observations": len(subset),
            "mean_probability": float(subset.p_up.mean()) if len(subset) else None,
            "observed_frequency": float((subset.outcome > 0).mean()) if len(subset) else None,
        })
    return result


def paired_crps_interval(candidate: pd.DataFrame, baseline: pd.DataFrame,
                         *, block_days=14, replicates=2000, seed=20261129) -> dict:
    """Circular day-block bootstrap; paired dates preserve shared difficulty."""
    if (not candidate.index.equals(baseline.index) or len(candidate) < block_days
            or type(block_days) is not int or block_days < 1
            or type(replicates) is not int or replicates < 2
            or not candidate.index.to_series().diff().dropna().eq(pd.Timedelta("1D")).all()):
        raise ValueError("Consecutive paired dates and sufficient data required")
    difference = (candidate.crps - baseline.crps).to_numpy()
    if not np.isfinite(difference).all():
        raise ValueError("Finite paired scores required")
    rng = np.random.default_rng(seed)
    n = len(difference)
    starts = rng.integers(n, size=(replicates, int(np.ceil(n / block_days))))
    positions = ((starts[:, :, None] + np.arange(block_days)) % n).reshape(replicates, -1)[:, :n]
    estimates = difference[positions].mean(axis=1)
    low, high = np.quantile(estimates, [.025, .975])
    return {"mean_difference": float(difference.mean()), "ci95": [float(low), float(high)],
            "block_days": block_days, "replicates": replicates,
            "negative_favors_candidate": True}

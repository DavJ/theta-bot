"""Replay the frozen empirical-path and allocation repairs using public spot bars."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research_directional_paths import crps, block_interval
from scripts.research_trajectory_filters import (
    FOLDS, calibration, fold_forecasts, performance, portfolio_budget)
from scripts.trajectory_archives import load_panel, SYMBOLS
from spot_bot.features import compute_features, FeatureConfig
from spot_bot.portfolio.forecast import TargetPortfolio
from spot_bot.portfolio.trend import TrendPortfolio
from spot_bot.research.empirical_paths import (
    MIN_BANK, MEMBERS, centers_from_states, historical_paths, risk_multiplier)
from spot_bot.research.trajectory_filters import (
    HORIZON, SEED, conviction, describe, posteriors, simulate_paths, volatility)
from spot_bot.strategies.multi_strategy import MultiStrategy


def asset_forecasts(task, *, last_only=False):
    symbol, close = task
    sid = SYMBOLS.index(symbol)
    posterior = posteriors(close, kind="ukf", theta=True, seed=SEED + sid)
    dates, states, covariances = zip(*posterior)
    levels = np.log(close.loc[list(dates)]).to_numpy()
    centers = centers_from_states(np.stack(states), levels)
    scales = volatility(np.stack(states))
    flat = np.zeros_like(centers)
    trailing = np.log(close).diff().pow(2).rolling(20).mean().pow(.5).clip(lower=.0001)
    simple_scales = trailing.loc[list(dates)].to_numpy()
    rows = []
    first = len(dates) - 1 if last_only else MIN_BANK + HORIZON - 1
    for t in range(first, len(dates)):
        day = dates[t]
        prefix = slice(None, t + 1)
        paths = {
            "gaussian": simulate_paths(states[t], covariances[t], levels[t], MEMBERS,
                                       [SEED, sid, day.toordinal()]),
            "ukf_empirical": historical_paths(levels[prefix], centers[prefix], scales[prefix]),
            "rms_empirical": historical_paths(levels[prefix], flat[prefix], simple_scales[prefix])}
        for method, ensemble in paths.items():
            sigma = simple_scales[t] if method == "rms_empirical" else scales[t]
            row = dict(date=day, symbol=symbol, model=method, **describe(ensemble, sigma))
            # Verification labels are never inputs to path generation or targets.
            if t + HORIZON < len(levels):
                realized = levels[t + HORIZON] - levels[t]
                row.update(actual=realized, crps=crps(ensemble[:, -1], realized),
                           actual_rms=np.sqrt(np.mean(np.diff(levels[t:t + HORIZON + 1])**2)))
            rows.append(row)
    result = pd.DataFrame(rows).set_index("date")
    result["trailing_rms"] = trailing.reindex(result.index).to_numpy()
    return result


def policies(markets, predictions):
    closes = pd.DataFrame({s: f.close for s, f in markets.items()})
    limits = dict(approach="momentum_vol", max_exposure=.5, asset_cap=.25)
    momentum = TrendPortfolio(**limits)
    weights = momentum.weights(closes)
    budget = portfolio_budget(closes)
    fusion = MultiStrategy("kalman_fusion", max_exposure=1., candle_interval="1D")
    signals = pd.DataFrame({s: fusion.generate_series(compute_features(f, FeatureConfig()))
                            for s, f in markets.items()})
    fusion_weights = (budget * signals).clip(0, .25)
    targets = {"fusion": fusion_weights, "fusion_trend": fusion_weights.where(closes.pct_change(30) > 0, 0.),
               "constant_90": .9 * weights}
    for model in ("gaussian", "ukf_empirical"):
        frame = predictions.loc[predictions.model == model].copy()
        frame["strength"] = conviction(frame, True)
        targets[model + "_gate"] = (budget * frame.pivot(columns="symbol", values="strength")).clip(0, .25)
    empirical = predictions.loc[predictions.model == "ukf_empirical"]
    for name, risk in (("momentum_tail", -empirical.pivot(columns="symbol", values="lo80")),
                       ("momentum_vol", empirical.pivot(columns="symbol", values="trailing_rms"))):
        targets[name] = weights * risk_multiplier(risk)
    return {"momentum": momentum, **{name: TargetPortfolio(**limits, targets=w.reindex_like(closes).fillna(0.))
                                     for name, w in targets.items()}}


def evaluate_forecasts(predictions, fold):
    by_model = {name: fold_forecasts(f, fold).sort_values(["date", "symbol"])
                for name, f in predictions.groupby("model")}
    result = {}
    for model, frame in by_model.items():
        stats = calibration(frame)
        stats.update(crps=frame.crps.mean(), brier=((frame.p_gain - (frame.actual > np.log1p(.0032)))**2).mean())
        indexed = frame.set_index("symbol", append=True).crps
        for other in ("gaussian", "rms_empirical"):
            reference = by_model[other].set_index("symbol", append=True).crps
            if not indexed.index.equals(reference.index) or indexed.isna().any():
                raise ValueError("Unpaired or immature labels")
            diff = (indexed - reference).groupby(level=0).mean()
            stats["delta_vs_" + other] = [diff.mean(), *block_interval(diff)]
        result[model] = stats
    return result


def run(cache, output, jobs):
    markets, manifest = load_panel(cache, holdout=True)
    pinned = Path(__file__).resolve().parents[1] / "docs/evaluation/TRAJECTORY_FILTER_SOURCES.json"
    if manifest != json.loads(pinned.read_text()):
        raise ValueError("Panel differs from frozen source manifest")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        data = pd.concat(pool.map(asset_forecasts, [(s, m.close) for s, m in markets.items()]))
        scores = {f: evaluate_forecasts(data, f) for f in FOLDS}
        candidates = policies(markets, data)
        ledger = {f: {name: {} for name in candidates} for f in FOLDS}
        tasks = ((markets, name, policy, fold, k) for fold in FOLDS
                 for name, policy in candidates.items() for k in (1, 2))
        for fold, name, cost, stats, _, _ in pool.map(performance, tasks):
            ledger[fold][name][cost] = {k: stats[k] for k in (
                "total_return", "cagr", "maxDD", "sharpe", "sortino", "trades_count", "mean_exposure")}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(forecasts=scores, portfolio=ledger), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    run(args.cache, args.out, args.jobs)

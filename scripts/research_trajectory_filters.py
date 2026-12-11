"""Chronological, offline six-policy comparison. See TRAJECTORY_FILTER_PROTOCOL.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.trajectory_archives import load_panel, SYMBOLS
from spot_bot.backtest.portfolio import run_portfolio_backtest
from spot_bot.features import compute_features, FeatureConfig
from spot_bot.portfolio.forecast import TargetPortfolio
from spot_bot.portfolio.trend import TrendPortfolio
from spot_bot.research.trajectory_filters import (
    SEED, SIZES, HORIZON, posteriors, simulate_paths, describe, volatility, conviction)
from spot_bot.strategies.multi_strategy import MultiStrategy

MODELS = {"ukf": ("ukf", False), "ukf_theta": ("ukf", True), "enkf_theta": ("enkf", True)}
FOLDS = {"development": ("2023-01-01", "2025-01-01"),
         "validation_2025": ("2025-01-01", "2026-01-01"),
         "validation_2026": ("2026-01-01", "2026-10-01"),
         "holdout": ("2026-11-01", "2026-11-29")}


def forecasts(task):
    symbol, model, close = task
    kind, theta = MODELS[model]
    sid = SYMBOLS.index(symbol)
    rows, comparisons = [], []
    for day, state, cov in posteriors(close, kind=kind, theta=theta, seed=SEED+sid):
        check = day.weekday() == 0 and "2025-01-01" <= day.date().isoformat() < "2026-10-01"
        paths = simulate_paths(state, cov, np.log(close.at[day]), 201 if check else 51,
                               [SEED, sid, day.toordinal()])
        sigma = volatility(state)
        stats = describe(paths[:51], sigma)
        row = dict(date=day, sigma=sigma, **stats)
        row.update({f"cov{i}_{j}": cov[i, j] for i, j in zip(*np.triu_indices(len(state)))})
        rows.append(row)
        if check:
            reference = describe(paths, sigma)
            for n in SIZES:
                data = stats if n == 51 else describe(paths[:n], sigma)
                endpoint = max(abs(data[k]-reference[k]) for k in ("lo80","hi80","lo95","hi95"))
                comparisons.append(dict(date=day, symbol=symbol, model=model, n=n,
                                        entropy=abs(data["entropy"]-reference["entropy"]),
                                        probability=abs(data["p_gain"]-reference["p_gain"]),
                                        endpoints=endpoint/(sigma*np.sqrt(HORIZON))))
    frame = pd.DataFrame(rows).set_index("date")
    # Labels live only in evaluation. At origin t, score t+1 ... t+5.
    ret = np.log(close).diff()
    frame["actual"] = np.log(close.shift(-HORIZON)/close)
    frame["actual_rms"] = np.sqrt(ret.pow(2).rolling(HORIZON).mean().shift(-HORIZON))
    frame["trailing_rms"] = np.sqrt(ret.pow(2).rolling(20).mean())
    return model, symbol, frame, comparisons


def fold_forecasts(frame, fold):
    start, end = (pd.Timestamp(d, tz="UTC") for d in FOLDS[fold])
    return frame.loc[(frame.index >= start) & (frame.index + pd.Timedelta(days=HORIZON) < end)]


def calibration(frame):
    out = {"origins_assets": len(frame)}
    for level in (80, 95):
        lo, hi = frame[f"lo{level}"], frame[f"hi{level}"]
        out[f"coverage{level}"] = frame.actual.between(lo, hi).mean()
        out[f"width{level}"] = (hi-lo).mean()
    out["vol_rmse"] = np.sqrt(np.mean((frame.rms-frame.actual_rms)**2))
    out["trailing_vol_rmse"] = np.sqrt(np.mean((frame.trailing_rms-frame.actual_rms)**2))
    out["mean_entropy_lost_to_pooling"] = (frame.fine_entropy-frame.pooled_entropy).mean()
    return out


def error_ablation(frames, fold):
    """Predict magnitude of terminal forecast error with and without entropy."""
    scores = [[], []]
    for frame in frames.values():
        train, test = fold_forecasts(frame, "development"), fold_forecasts(frame, fold)
        controls = ["sigma", "trailing_rms", "rms"] + list(frame.filter(regex="^cov").columns)
        for losses, extras in zip(scores, ([], ["entropy"])):
            cols = controls + extras
            reg = make_pipeline(StandardScaler(), Ridge(alpha=10))
            reg.fit(train[cols], abs(train.actual-train["mean"]))
            losses.append(abs(reg.predict(test[cols])-abs(test.actual-test["mean"])))
    baseline, extended = (pd.concat(loss, axis=1).mean(axis=1).to_numpy() for loss in scores)
    delta = extended - baseline
    # Resample dates jointly across assets; preserve overlapping targets locally.
    rng = np.random.default_rng(SEED)
    blocks = rng.integers(len(delta), size=(2000, (len(delta)+13)//14))
    indices = ((blocks[..., None] + np.arange(14)) % len(delta)).reshape(2000, -1)[:, :len(delta)]
    interval = np.quantile(delta[indices].mean(axis=1), [.025, .975])
    return dict(control_mae=baseline.mean(), with_entropy_mae=extended.mean(), change=delta.mean(),
                paired_block14_95=interval.tolist())


def portfolio_budget(closes):
    invvol = 1/closes.pct_change(fill_method=None).rolling(60).std(ddof=0).clip(lower=.0001)
    return .5 * invvol.div(invvol.sum(axis=1), axis=0)


def portfolio_policies(markets, predictions):
    closes = pd.DataFrame({s: f.close for s, f in markets.items()})
    budget = portfolio_budget(closes)
    limits = dict(approach="momentum_vol", max_exposure=.5, asset_cap=.25)
    result = {"momentum": TrendPortfolio(**limits)}
    fusion = MultiStrategy("kalman_fusion", max_exposure=1., candle_interval="1D")
    signals = {s: fusion.generate_series(compute_features(f, FeatureConfig())) for s, f in markets.items()}
    strengths = {"kalman_fusion": pd.DataFrame(signals)}
    for name, model, entropy in (("ukf", "ukf", False), ("ukf_theta", "ukf_theta", False),
                                 ("ukf_theta_mste", "ukf_theta", True),
                                 ("enkf_theta_mste", "enkf_theta", True)):
        strengths[name] = pd.DataFrame({s: conviction(df, entropy) for s, df in predictions[model].items()})
    for name, strength in strengths.items():
        targets = (budget * strength).reindex_like(closes).fillna(0.).clip(0, .25)
        result[name] = TargetPortfolio(**limits, targets=targets)
    return result


def performance(task):
    markets, name, policy, fold, multiplier = task
    start, end = FOLDS[fold]
    equity, trades, stats = run_portfolio_backtest(markets, policy, start=start, end=end,
        fee_rate=.001*multiplier, slippage_bps=5*multiplier, spread_bps=2*multiplier)
    daily = np.diff(np.log(np.r_[1000., equity.equity]))
    simple = np.expm1(daily)
    downside = np.sqrt(np.mean(np.minimum(simple, 0.)**2))
    stats.update(cagr=np.expm1(daily.sum()*365/len(equity)),
                 sortino=simple.mean()/downside*np.sqrt(365) if downside > 0 else None)
    return fold, name, str(multiplier), stats, equity, trades


def run(cache, out, holdout, jobs):
    markets, manifests = load_panel(cache, holdout=holdout)
    out.mkdir(parents=True, exist_ok=True)
    predictions = {model: {} for model in MODELS}
    comparisons = []
    folds = [f for f in FOLDS if f != "holdout" or holdout]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [(s, m, f.close) for m in MODELS for s, f in markets.items()]
        for model, symbol, frame, differences in pool.map(forecasts, tasks):
            predictions[model][symbol] = frame
            comparisons.extend(differences)
            frame.to_csv(out/f"forecast_{model}_{symbol}.csv")
        print("Forecasts complete", flush=True)
        policies = portfolio_policies(markets, predictions)
        results = {fold: {name: {} for name in policies} for fold in folds}
        tasks = [(markets, name, policy, fold, cost) for fold in folds
                 for name, policy in policies.items() for cost in (1, 2)]
        for fold, name, cost, stats, equity, trades in pool.map(performance, tasks):
            results[fold][name][cost] = stats
            equity.to_csv(out/f"{fold}_{name}_{cost}_equity.csv", index=False)
            trades.to_csv(out/f"{fold}_{name}_{cost}_trades.csv", index=False)
    diagnostics, ablation = {}, {}
    for fold in folds:
        diagnostics[fold] = {m: calibration(pd.concat([fold_forecasts(f, fold) for f in frames.values()]))
                             for m, frames in predictions.items()}
        if fold != "development":
            ablation[fold] = error_ablation(predictions["ukf_theta"], fold)
    convergence = pd.DataFrame(comparisons)
    convergence.to_csv(out/"convergence_by_origin.csv", index=False)
    grouped = convergence.groupby(["model", "n"])[["entropy", "probability", "endpoints"]].mean()
    grouped["pass"] = (grouped.entropy <= .05) & (grouped.probability <= .05) & (grouped.endpoints <= .10)
    report = dict(seed=SEED, portfolio=results, calibration=diagnostics, error_ablation=ablation,
                  convergence=grouped.reset_index().to_dict("records"), archive_count=len(manifests))
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    (out/"sources.json").write_text(json.dumps(manifests, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", action="store_true", help="Include the frozen November block")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.cache, args.out, args.holdout, args.jobs)

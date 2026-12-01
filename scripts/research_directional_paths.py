"""Paired initial-condition experiment on previously used dates. No model selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.research_trajectory_filters import FOLDS, fold_forecasts, performance, portfolio_budget
from scripts.trajectory_archives import load_panel, SYMBOLS
from spot_bot.portfolio.forecast import TargetPortfolio
from spot_bot.research.directional_paths import forecast_designs
from spot_bot.research.trajectory_filters import SEED, HORIZON, posteriors, describe, volatility, conviction, transition

SEEDS = (SEED, SEED+1, SEED+2)
DESIGNS = ("iid", "paired", "pca", "sv")


def crps(samples, outcome):
    n = len(samples)
    weights = (2*np.arange(1, n+1)-n-1)/n**2
    return np.abs(samples-outcome).mean() - np.sort(samples) @ weights


def asset_forecasts(task):
    symbol, close = task
    sid = SYMBOLS.index(symbol)
    level = np.log(close)
    actual = level.shift(-HORIZON)-level
    rows = []
    for day, state, cov in posteriors(close, kind="ukf", theta=True, seed=SEED+sid):
        if day < pd.Timestamp("2022-12-26", tz="UTC"):
            continue
        center = state.copy()
        for _ in range(HORIZON):
            center = transition(center)
        drift = center[0] - level.at[day]
        for seed in SEEDS:
            paths, share = forecast_designs(state, cov, level.at[day], [seed, sid, day.toordinal()])
            for design, path in paths.items():
                target = actual.at[day]  # scoring only
                stats = describe(path, volatility(state))
                rows.append(dict(date=day, symbol=symbol, design=design, seed=seed, **stats,
                                 initial_share=share, drift=drift, actual=target, crps=crps(path[:, -1], target)))
    return pd.DataFrame(rows)


def block_interval(series):
    rng = np.random.default_rng(SEED)
    values = series.to_numpy()
    n = len(values)
    starts = rng.integers(n, size=(2000, (n+13)//14))
    idx = ((starts[..., None]+np.arange(14))%n).reshape(2000, -1)[:, :n]
    return np.quantile(values[idx].mean(axis=1), [.025, .975]).tolist()


def score_fold(group, base, fold):
    group = fold_forecasts(group, fold)
    base = fold_forecasts(base, fold)
    paired = group.set_index("symbol", append=True).crps - base.set_index("symbol", append=True).crps
    if paired.isna().any():
        raise ValueError("Missing or non-mature forecast in paired scoring")
    return dict(n=len(group), coverage80=group.actual.between(group.lo80, group.hi80).mean(),
                coverage95=group.actual.between(group.lo95, group.hi95).mean(),
                crps=group.crps.mean(), delta_crps=paired.mean(),
                delta_crps_block95=block_interval(paired.groupby(level=0).mean()),
                width80=(group.hi80-group.lo80).mean(),
                drift_mae=(group.drift-group.actual).abs().mean(), zero_drift_mae=group.actual.abs().mean(),
                median_abs_drift=group.drift.abs().median(), median_abs_outcome=group.actual.abs().median(),
                initial_share=group.initial_share.mean(), median_p=group.p_gain.median(),
                median_gate=(.52+.08*(1-np.exp(-group.entropy))).median())


def plot_example(close, out):
    # First five complete days of the previously evaluated November window.
    origin = pd.Timestamp("2026-10-31", tz="UTC")
    _, state, cov = posteriors(close.loc[:origin], kind="ukf", theta=True, seed=SEED)[-1]
    level = np.log(close.at[origin])
    paths, _ = forecast_designs(state, cov, level, [SEED, SYMBOLS.index("BTCUSDT"), origin.toordinal()])
    realized = 100*(close.loc[origin:].iloc[:HORIZON+1]/close.at[origin]-1)
    days = np.arange(HORIZON+1)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 3.6), layout="constrained")
    for ax, name, label in zip(axes, ("iid", "sv"), ("Random initial states", "Forecast-sensitive direction")):
        values = 100*np.expm1(paths[name])
        ax.plot(days, np.column_stack([np.zeros(len(values)), values]).T,
                color="#27798a", alpha=.17, linewidth=.8)
        ax.plot(days, realized, "o-", color="#8c3125", linewidth=2, label="Observed BTC/USDT")
        ax.set(title=label, xlabel="Days after October 31 close", xticks=days)
        ax.axhline(0, color="grey", lw=.6)
    axes[0].set_ylabel("Return since forecast origin (%)")
    axes[1].legend(frameon=False, loc="best")
    with plt.rc_context({"svg.hashsalt": "thetabot-directional-paths"}):
        fig.savefig(out/"directional_paths.svg", metadata={"Date": None})
    plt.close(fig)


def run(cache, out, jobs):
    markets, manifests = load_panel(cache, holdout=True)
    expected = Path(__file__).resolve().parents[1]/"docs/evaluation/TRAJECTORY_FILTER_SOURCES.json"
    if manifests != json.loads(expected.read_text()):
        raise ValueError("Data differ from frozen archive manifest")
    closes = pd.DataFrame({s: f.close for s, f in markets.items()})
    budget = portfolio_budget(closes)
    out.mkdir(parents=True, exist_ok=True)
    plot_example(closes["BTCUSDT"], out)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        frame = pd.concat(pool.map(asset_forecasts, [(s, f.close) for s, f in markets.items()]))
        frame.to_csv(out/"directional_origins.csv.gz", index=False)
        frame = frame.set_index("date").sort_index()
        diagnostics, tasks = [], []
        for seed in SEEDS:
            base = frame[(frame.seed == seed) & (frame.design == "iid")]
            for design in DESIGNS:
                group = frame[(frame.seed == seed) & (frame.design == design)]
                strength = conviction(group.set_index("symbol", append=True), True).unstack("symbol")
                targets = (budget * strength).reindex_like(closes)
                policy = TargetPortfolio(approach="momentum_vol", max_exposure=.5, asset_cap=.25,
                                         targets=targets.fillna(0.).clip(0, .25))
                for fold, (start, end) in FOLDS.items():
                    # Only Monday opens may enter. The target was fixed the previous close.
                    scheduled = policy.targets.shift(1)
                    scheduled = scheduled[(scheduled.index >= start) & (scheduled.index < end)
                                          & (scheduled.index.weekday == policy.rebalance_weekday)]
                    diagnostics.append(dict(seed=seed, design=design, fold=fold,
                        **score_fold(group, base, fold), monday_asset_slots=scheduled.size,
                        positive_targets=int((scheduled > 0).sum().sum()),
                        targets_above_band=int((scheduled >= policy.rebalance_band).sum().sum())))
                    for cost in (1, 2):
                        tasks.append((markets, f"{seed}_{design}", policy, fold, cost))
        by_key = {(str(d["seed"]), d["design"], d["fold"]): d for d in diagnostics}
        for fold, name, cost, result, _, trades in pool.map(performance, tasks):
            seed, design = name.split("_")
            row = by_key[seed, design, fold]
            row["net_"+cost] = result["total_return"]
            if cost == "1":
                row.update(exposure=result["mean_exposure"], dd=result["maxDD"],
                           buys=int((trades.side == "buy").sum()), fills=len(trades))
    pd.DataFrame(diagnostics).to_json(out/"directional_results.json", orient="records",
                                      indent=2, double_precision=12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.cache, args.out, args.jobs)

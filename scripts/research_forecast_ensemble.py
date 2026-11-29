"""Offline one-day ensemble reliability experiment; no portfolio or exchange API.

Fixed protocol: docs/evaluation/FORECAST_ENSEMBLE_RESEARCH_PLAN.md.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research_dual_scale import load_archives
from spot_bot.core.cost_model import compute_round_trip_cost
from spot_bot.evaluate import EvaluationConfig
from spot_bot.features import FeatureConfig, compute_features
from spot_bot.research.forecast_ensemble import (
    EnsembleConfig, METHODS, paired_crps_interval, predictive_ensembles,
    score_members, summarize_scores,
)
from spot_bot.strategies.forecast_fusion import calibrate_and_fuse
from spot_bot.strategies.multi_strategy import MultiStrategy


PROTOCOL = Path("docs/evaluation/FORECAST_ENSEMBLE_RESEARCH_PLAN.md")
SOURCE_NAMES = ("theta", "momentum", "ema_trend", "breakout", "range_reversion")


def daily_point_forecasts(data, config=EvaluationConfig()):
    """Use daily labels directly; never resample an hourly first() diagnostic."""
    timestamps = pd.DatetimeIndex(pd.to_datetime(data.timestamp, utc=True))
    last_hours = pd.Series(timestamps, index=timestamps).resample("1D").max()
    if (last_hours.isna().any() or not last_hours.dt.hour.eq(23).all()):
        raise ValueError("Every input UTC day needs its actual final hourly candle")
    features = compute_features(data, FeatureConfig(
        base=config.base, rv_window=config.rv_window, conc_window=config.conc_window,
        psi_mode=config.psi_mode, psi_window=config.psi_window,
    ))
    features = features.dropna(subset=["C", "S", "rv", "close"])
    if features.empty:
        raise ValueError("Insufficient completed feature history")
    model = MultiStrategy("kalman_fusion", config.max_exposure, config.fee_rate,
                          config.slippage_bps, config.spread_bps)
    _, daily, _, scores, _, _ = model._daily_models(features)
    daily = daily.loc[daily.index <= timestamps[-1] + pd.Timedelta("1h")]
    diagnostics = calibrate_and_fuse(scores.reindex(daily.index), daily)
    return daily, diagnostics[[*(f"forecast_{s}" for s in SOURCE_NAMES), "fused_return", "mean_return"]]


def evaluate_forecasts(close, forecasts, ensemble_config=EnsembleConfig(), *, cost=0.0032):
    sources = tuple(f"forecast_{s}" for s in SOURCE_NAMES)
    result = predictive_ensembles(forecasts, close, sources, ensemble_config)
    outcome = np.log(close).diff().shift(-1)
    scores = {name: score_members(members, outcome, cost=cost) for name, members in result.members.items()}
    periods = {}
    for name, start, end in (("2025", "2025-01-01", "2026-01-01"),
                             ("2026_Jan_Sep", "2026-01-01", "2026-10-01")):
        frames = {key: value.loc[(value.index >= pd.Timestamp(start, tz="UTC"))
                                & (value.index < pd.Timestamp(end, tz="UTC"))]
                  for key, value in scores.items()}
        if any(not frame.index.equals(frames["historical_returns"].index) for frame in frames.values()):
            raise AssertionError("Methods must share identical scored dates")
        periods[name] = {key: summarize_scores(value) for key, value in frames.items()}
        for key, value in frames.items():
            if len(value) >= 14:
                periods[name][key]["crps_vs_historical"] = paired_crps_interval(value, frames["historical_returns"])
    return result, scores, periods


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("bench_out/forecast_ensemble"))
    parser.add_argument("--as-of", default=None)
    args = parser.parse_args(argv)
    config, ensemble_config = EvaluationConfig(), EnsembleConfig()
    as_of = pd.to_datetime(args.as_of, utc=True) if args.as_of else pd.Timestamp.now(tz="UTC")
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = {"protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "ensemble_config": asdict(ensemble_config), "point_model_config": asdict(config),
              "methods": list(METHODS), "written_before_scoring": True}
    (args.out / "frozen_protocol.json").write_text(json.dumps(frozen, indent=2) + "\n")
    data, manifests = load_archives(args.csv, config, as_of)
    print(f"Verified {len(data)} hourly candles; generating causal daily forecasts", flush=True)
    close, forecasts = daily_point_forecasts(data, config)
    cost = compute_round_trip_cost(config.fee_rate, config.slippage_bps, config.spread_bps)
    result, scores, periods = evaluate_forecasts(close, forecasts, ensemble_config, cost=cost)
    report = {
        **frozen, "protocol": str(PROTOCOL), "as_of": str(as_of), "rows": len(data),
        "forecast_horizon": "one UTC day; origin t matures at t+1 day", "cost_event_threshold": cost,
        "periods": periods, "data_provenance": manifests,
        "live_eligible": False, "confirmatory_lockbox_passed": False,
        "limitations": [
            "2025 and 2026 are reused history; results are diagnostic, not fresh confirmatory evidence.",
            "No strategy, P&L, portfolio risk or live execution is evaluated or changed.",
            "60-day empirical residual stability is assumed; regime shifts and unseen tails remain unmodeled.",
            "50-member probabilities and tail quantiles contain Monte Carlo error; members are not independent truth observations.",
            "Controls are expected-return estimates, separate from predictive outcome uncertainty.",
            "Block-bootstrap intervals describe this fixed comparison, not all earlier research/model selection.",
            "This first experiment is a one-day distribution, not a recursive multi-day dynamical ensemble.",
        ],
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    forecasts.to_csv(args.out / "point_forecasts.csv")
    for name, members in result.members.items():
        members.to_parquet(args.out / f"{name}_members.parquet")
        scores[name].to_csv(args.out / f"{name}_scores.csv")
    audit = pd.concat([close.rename("close"), result.history_count, result.last_observation, result.control], axis=1)
    audit.to_csv(args.out / "forecast_audit.csv")
    lines = ["# One-day forecast ensemble diagnostic", "", "Reused history; no fresh lockbox or trading result.", "",
             "CRPS and interval width use log-return units. Lower CRPS/Brier is better.", "",
             "| Period | Method | N | CRPS | Brier up | 80% coverage | 95% coverage | Spread/RMSE |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for period, methods in periods.items():
        for name, stats in methods.items():
            if stats["observations"]:
                lines.append(f"| {period} | {name} | {stats['observations']} | {stats['crps']:.6f} | "
                             f"{stats['brier_up']:.4f} | {stats['coverage80']:.1%} | {stats['coverage95']:.1%} | "
                             f"{stats['spread_rmse_ratio']:.3f} |")
    lines += ["", "The control forecast is excluded from probability counts.", "",
              "Full evidence: summary.json, point_forecasts.csv, forecast_audit.csv, per-method scores and members."]
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

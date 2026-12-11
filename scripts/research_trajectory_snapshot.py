"""Reproduce the dated paper forecast using only completed bars through November 30."""
import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.research_trajectory_repairs import asset_forecasts
from scripts.trajectory_archives import load_panel, read_period


def snapshot(cache):
    markets, manifests = load_panel(cache, holdout=True)
    pinned = Path(__file__).resolve().parents[1] / "docs/evaluation/TRAJECTORY_FILTER_SOURCES.json"
    if manifests != json.loads(pinned.read_text()):
        raise ValueError("Panel differs from frozen source manifest")
    sources, forecasts = [], {}
    for symbol, market in markets.items():
        parts = [market]
        for date in ("2026-11-29", "2026-11-30"):
            _, frame, source = read_period(cache, symbol, date)
            parts.append(frame.set_index("timestamp"))
            sources.append(source)
        close = pd.concat(parts).close
        frame = asset_forecasts((symbol, close), last_only=True)
        forecasts[symbol] = dict(origin_close=float(close.iloc[-1]), models=frame.set_index("model")[
            ["mean", "p_gain", "lo80", "hi80", "lo95", "hi95", "rms", "entropy"]].to_dict("index"))
    return dict(origin_bar_utc="2026-11-30", terminal_bar_utc="2026-12-05", sources=sources,
                forecasts=forecasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(snapshot(args.cache), indent=2, allow_nan=False) + "\n")

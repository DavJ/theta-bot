# One-day predictive ensemble: agreement is severely underdispersed

The spread of the five existing expected-return forecasts fails as a prediction
interval for the next realized return. Adding their matured historical errors
greatly improves coverage, but does not beat the simple empirical-return baseline
in this fixed diagnostic. This establishes neither a new trading edge nor a
profitable strategy. No trading/execution settings change.

## Fixed comparison and data

Protocol: [FORECAST_ENSEMBLE_RESEARCH_PLAN.md](FORECAST_ENSEMBLE_RESEARCH_PLAN.md).
Full numeric results, probability reliability bins, paired-bootstrap intervals,
code hashes and source manifests:
[THETABOT_FORECAST_ENSEMBLE_2026-11-29.json](THETABOT_FORECAST_ENSEMBLE_2026-11-29.json).

57 official Binance BTCUSDT monthly hourly archives, January 2022–September 2026,
were downloaded and their published SHA-256 checksums verified: 41,615 candles.
The declared missing 2023-03-24 13:00 UTC candle is preserved. Every day's final
23:00 hourly candle is present. Daily close labels mark availability at the
following midnight; origin t forecasts close(t+1)/close(t)-1. The first/last
2025 origins are January 1/December 31 and their last outcome matures January 1,
2026. The 2026 origins end September 30, with the final outcome at October 1.

All models are evaluated on the same 365 and 273 origins respectively. Prior
completed outcomes can update models during evaluation, as in an online forecast;
no future label, model choice or score selects parameters. Both periods were
used in earlier research and are **diagnostic reused history**, not a fresh lockbox.

## Results

CRPS is in daily log-return units; lower is better. An 80% interval ideally
covers about 80% of outcomes over repeated comparable cases. Values below are
observed coverage, not confidence levels of individual predictions.

| Period | Distribution | CRPS | Brier: growth | 80% coverage | 95% coverage |
|---|---|---:|---:|---:|---:|
| 2025 | Source agreement only | 0.015295 | 0.4258 | 6.6% | 6.6% |
| 2025 | Sources + historical errors | 0.012036 | 0.2548 | 76.7% | 91.0% |
| 2025 | Kalman + historical errors | 0.012035 | 0.2592 | 76.7% | 91.8% |
| 2025 | Historical returns | 0.012027 | 0.2580 | 76.7% | 91.8% |
| Jan–Sep 2026 | Source agreement only | 0.015943 | 0.4251 | 7.3% | 7.3% |
| Jan–Sep 2026 | Sources + historical errors | 0.012723 | 0.2577 | 75.1% | 89.4% |
| Jan–Sep 2026 | Kalman + historical errors | 0.012704 | 0.2552 | 75.5% | 89.4% |
| Jan–Sep 2026 | Historical returns | 0.012696 | 0.2538 | 75.1% | 89.4% |

The mean 80% agreement-only interval has log-return width 0.00234 / 0.00218,
against 0.05052 / 0.04851 for sources plus historical errors. Thus the five
conditional-mean estimates agree much more closely than future returns fluctuate.
Repeating those means to form 50 members cannot recover omitted outcome risk.

Paired circular 14-day block-bootstrap 95% intervals for CRPS differences
(candidate minus historical baseline, negative favors candidate):

| Candidate | 2025 | Jan–Sep 2026 |
|---|---:|---:|
| Agreement only | [0.002542, 0.003991] | [0.002517, 0.004008] |
| Sources + errors | [-0.0000313, 0.0000476] | [-0.0000231, 0.0000739] |
| Kalman + errors | [-0.000000922, 0.0000160] | [-0.00000716, 0.0000226] |

The error-aware methods are near the historical baseline and their intervals
include zero. Their tail coverage also remains below nominal. These intervals
describe this comparison under block-bootstrap assumptions, not all prior trials.
No positive confirmatory claim or P&L claim follows.

## Verification and reproduction

The final regression suite passed 466 tests with pandas 3.1.1 / NumPy 2.5.5;
the new ensemble module contains 16 focused tests. The pre-existing optional-Arrow
absence test now selects Python string storage while simulating missing pyarrow,
so pandas does not reuse an already cached Arrow string backend. A separate
real-data prefix check compared 1,075 daily forecast rows from data ending at
2025-01-01 UTC against the full-history calculation: all matched within declared
floating-point tolerance. The complete market replay also matches the original
pandas 2.2.3 / NumPy 2.3.5 metrics within 1e-12. Tests cover future mutation, dataset extension,
duplicate sources, shared errors, exact score examples and invalid daily inputs.

```bash
python -m pytest -q tests
python -m scripts.research_forecast_ensemble \
  --csv data/raw/BTCUSDT_1h_2022_2023.csv \
        data/raw/BTCUSDT_1h_2024_2025.csv \
        data/raw/BTCUSDT_1h_2026_01_09.csv \
  --as-of 2026-11-29T00:00:00Z --out bench_out/forecast_ensemble
```

Download those three ranges with the existing `scripts.download_binance_archive`,
`--allow-gaps`, `--timeframe 1h` and matching output paths. Each call is limited
to 24 months. The evaluator requires manifests and rejects the bundled simulated
sample as market evidence. Generated audit tables, per-origin scores and full
50-member distributions remain in `bench_out/forecast_ensemble`.

The first experiment is a one-day predictive distribution. A recursive multiday
state ensemble, parameter bootstrap, unseen-tail stress, probability recalibration
and portfolio validation are separate future experiments requiring fixed protocols.

# Can the five-day forecasts and the trading rules be repaired?

Using observed five-day error paths improved the UKF's distribution score and outer interval coverage in both long validation blocks. Choosing trades from its five-day gain probability still left the portfolio almost entirely in cash. Using the existing momentum signal for direction and the repaired UKF for position sizing gave a modest improvement over momentum in those two blocks. Standalone volatility sizing did better in January–September 2026.

All calendar blocks have been inspected previously. The design was committed before this replay. The panel covers BTC, ETH and BNB against USDT on Binance spot. The Kraken execution comparison is separate. See the [repair protocol](TRAJECTORY_REPAIR_PROTOCOL.md) and [original audit and venue assumptions](TRAJECTORY_MODEL_NOTES.md).

## Forecast calibration

At each daily close the UKF supplies the central path and a daily volatility scale. We retain the last 252 fully observed five-day paths of forecast errors in units of their original volatility. The last eligible historical path ends on today's close. We subtract the average error curve, sample one whole curve at each of 51 evenly spaced terminal ranks and rescale to today's volatility. One simulated member thus retains the historical sequence of shocks across all five days. All members have probability 1/51. The comparison with a zero-drift, trailing-RMS model uses exactly the same sampling scheme.

| Period | Model | Terminal CRPS ↓ | 80% coverage | 95% coverage | Mean 95% width¹ | Volatility RMSE ↓ |
|---|---|---:|---:|---:|---:|---:|
| 2025 | Gaussian UKF | .03523 | 79.5% | 90.9% | .2384 | .01652 |
| | Empirical UKF | .03472 | 78.9% | 93.9% | .2760 | .01887 |
| | Empirical zero-drift | .03480 | 78.9% | 93.9% | .2825 | .01938 |
| Jan–Sep 2026 | Gaussian UKF | .03340 | 79.1% | 88.8% | .2100 | .01624 |
| | Empirical UKF | .03259 | 80.2% | 90.5% | .2529 | .01878 |
| | Empirical zero-drift | .03254 | 79.6% | 91.0% | .2561 | .01989 |
| Nov 1–28 replay | Gaussian UKF | .04392 | 59.4% | 79.7% | .2216 | .01451 |
| | Empirical UKF | .04321 | 56.5% | 82.6% | .2472 | .01611 |
| | Empirical zero-drift | .04404 | 59.4% | 84.1% | .2646 | .01860 |

¹ Upper minus lower bound in cumulative log-return units. CRPS scores the complete terminal distribution. RMS is the root mean square of the five daily log returns, without annualization. The empirical UKF's lower CRPS relative to the Gaussian baseline had paired 14-day block intervals of [−.00090, −.00010] and [−.00138, −.00034] in the two longer validation blocks. Against empirical zero-drift both intervals crossed zero. The Gaussian model did better at forecasting realized RMS. In November only 23 overlapping dates × three assets were scoreable. Coverage of the empirical UKF's 80% band fell to 39 of 69, down from 41. Its 95% band covered 57, up from 55. Historical error paths can still miss a change of regime.

## Portfolio replay

Net period returns with 10 bp fee, 2 bp full spread and 5 bp slippage per side. Columns marked 2× double all costs. The last three columns use base costs. DD is peak-to-trough drawdown on daily closing equity. All targets use completed data and the same next-open simulator.

| Policy | 2025 | 2025 2× | Jan–Sep 2026 | Jan–Sep 2× | Nov 1–28 | DD 2025 | DD Jan–Sep |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original momentum | +19.59% | +17.70% | +10.18% | +8.57% | 0.00% | −9.78% | −9.38% |
| Momentum × 90% | +17.59% | +16.15% | +9.17% | +7.59% | 0.00% | −8.79% | −8.47% |
| Momentum with trailing-volatility sizing | +18.89% | +17.03% | +11.48% | +9.66% | 0.00% | −8.13% | −8.80% |
| Momentum with empirical UKF downside sizing | +20.78% | +18.89% | +10.78% | +9.13% | 0.00% | −8.18% | −8.80% |
| Gaussian UKF + Theta + MSTE entry | +0.04% | −0.11% | −0.46% | −0.62% | 0.00% | −0.24% | −0.66% |
| Empirical UKF + Theta + MSTE entry | −0.05% | −0.06% | 0.00% | 0.00% | 0.00% | −0.18% | 0.00% |
| Original Kalman fusion | −1.19% | −1.44% | −14.36% | −14.52% | −7.55% | −18.31% | −17.36% |
| Kalman fusion with positive 30-day trend required | +17.42% | +16.13% | −3.58% | −3.92% | 0.00% | −8.33% | −4.96% |

The empirical entry rule executed four fills in 2025 and zero in both 2026 replays. The trend gate removed every November fusion trade, and fusion still lost money in January–September. UKF downside sizing cut an eligible asset's momentum target by half when its forecast 10th-percentile loss exceeded its own historical 80th percentile. Mean exposure was 20.96% versus 21.96% for plain momentum in 2025 and 27.64% versus 28.13% in January–September. The downside-sized variant returned 14.67% annualized in the nine-month block. In the 2023–24 development block it underperformed momentum (+55.19% vs +61.40% cumulative). Positive returns under that design do not establish incremental value for MSTE, which is used in the standalone entry rule.

[Full results including CAGR, Sharpe, Sortino, exposure, Brier scores and block intervals](TRAJECTORY_REPAIR_RESULTS.json)

## Forward check

The separate [dated paper forecast](TRAJECTORY_FORECAST_2026-11-30.json) fixes the three models' forecasts from the November 30 UTC daily close. Its five-day outcome is the December 5 UTC close, available December 6 at 00:00 UTC. The snapshot was published on December 1, during the first target bar. Its inputs stop at the November 30 bar. For each asset, compare ln(terminal close / origin close) to the published bounds. The single subsequent outcome per asset can check a recorded prediction; calibration and trading performance require a longer forward window.

## Reproduce

From the repository root with research requirements installed:

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.research_trajectory_repairs --cache data/raw/trajectory_zips --out bench_out/repairs.json --jobs 4
OPENBLAS_NUM_THREADS=1 python -m scripts.research_trajectory_snapshot --cache data/raw/trajectory_zips --out bench_out/forecast_2026-11-30.json
python -m pytest -q tests/test_trajectory_repairs.py
~~~

The three frozen trading baselines reproduce their previously published net returns for all four blocks at both cost settings (24 comparisons). The original 258 archive hashes are checked on replay. The snapshot also records the six later source archives.

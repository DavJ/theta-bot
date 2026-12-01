# Five-day trajectory forecasts: calibration and spot portfolio results

The primary UKF + Theta + MSTE strategy failed the 10–20% net annual return objective. Its November account remained in cash throughout. In the two reused validation folds the mean invested fraction was only 0.16% and 0.26%. Small drawdowns here reflect that low exposure. The error-control experiment found no reliable incremental value from entropy.

Protocol commit [2a7a93d](https://github.com/DavJ/theta-bot/commit/2a7a93d34d2631ebeef0961ac83e7a26cf31a46a), model/runner freeze [bcfd591](https://github.com/DavJ/theta-bot/commit/bcfd5915166f72d058018d5639f97e2fcbdc6d54). Project branches reviewed included the October strategy research and the November 29 ensemble. November 1–28 was withheld from model development and is now consumed. This retrospective project lockbox has 28 days, including four Mondays. It cannot establish an annual edge.

## Portfolio results

Net period returns on BTCUSDT, ETHUSDT and BNBUSDT, with 1,000 USDT and a separate account reset at each fold. October 2026 supplied observation history only. The 2025 and Jan–Sep 2026 momentum figures reproduce the reference to two decimals.

| Policy | Development 2023–24 | 2025 | Jan–Sep 2026 | November 1–28 | November at 2× costs |
|---|---:|---:|---:|---:|---:|
| momentum | +61.40% | +19.59% | +10.18% | +0.00% | +0.00% |
| kalman_fusion | +51.58% | -1.19% | -14.36% | -7.55% | -7.65% |
| ukf | +1.38% | -0.13% | -0.45% | +0.00% | +0.00% |
| ukf_theta | +0.59% | -0.34% | -0.74% | +0.00% | +0.00% |
| ukf_theta_mste | +0.57% | +0.04% | -0.46% | +0.00% | +0.00% |
| enkf_theta_mste | +0.56% | -0.51% | -0.58% | +0.00% | +0.00% |

### Primary candidate risk and cost detail

| Fold | Net CAGR | Sharpe | Sortino | Close max DD | Intraday DD bound | Executions | Net period return at 2× costs |
|---|---:|---:|---:|---:|---:|---:|---:|
| development | +0.29% | 0.42 | 0.69 | -0.51% | -0.82% | 52 | +0.24% |
| validation_2025 | +0.04% | 0.14 | 0.29 | -0.24% | -0.68% | 26 | -0.11% |
| validation_2026 | -0.62% | -1.16 | -1.37 | -0.66% | -0.82% | 24 | -0.62% |
| holdout | +0.00% | n/a | n/a | 0.00% | 0.00% | 0 | +0.00% |

Ratios use daily simple returns, a zero risk-free rate and 365 days. Sortino uses the RMS of negative returns over all days. The engine stores Sharpe as zero for flat accounts; the table uses n/a. The intraday bound combines high/low marks conservatively. Positions at fold end are marked at close. Fees, spread and slippage all double in the stress replay.

## Probability intervals and volatility

The trade overlay does not recalibrate the UKF+Theta distribution. Coverage counts all five-day forecasts with origin and terminal close inside the fold. Error of volatility predictions is RMSE in daily log-return units against RMS over the next five increments. The baseline uses the trailing 20 daily returns.

| Fold | Asset-origins | 80% coverage | 95% coverage | UKF+Theta vol RMSE | Trailing vol RMSE | Fine minus pooled entropy (nat) |
|---|---:|---:|---:|---:|---:|---:|
| development | 2178 | 76.6% | 89.2% | 0.01420 | 0.01430 | 0.327 |
| validation_2025 | 1080 | 79.5% | 90.9% | 0.01652 | 0.01682 | 0.325 |
| validation_2026 | 804 | 79.1% | 88.8% | 0.01624 | 0.01647 | 0.328 |
| holdout | 69 | 59.4% | 79.7% | 0.01451 | 0.01512 | 0.327 |

In November, 41/69 outcomes fell inside the nominal 80% band and 55/69 inside the 95% band. These are 23 overlapping origins across three correlated assets. The intervals undercovered; the modest RMS improvement does not compensate for poor tail coverage. Momentum and fusion settlement policies do not emit five-day predictive distributions. All interval widths and results for the three probabilistic models are in the JSON.

## Does entropy add information?

Three per-asset ridge models fit only development outcomes. Their target is the absolute error of the UKF+Theta terminal mean. Controls include trailing RMS, filtered volatility, predictive RMS and every upper-triangular posterior covariance entry. Compare adding one MSTE feature. Negative change in test MAE favors entropy. The paired circular block bootstrap resamples 14 consecutive origin dates with the assets kept together. Intervals for November have especially limited precision.

| Fold | Control MAE | With MSTE | Change | Paired 95% interval |
|---|---:|---:|---:|---:|
| validation_2025 | 0.032760 | 0.032763 | +0.000004 | [-0.000078, +0.000077] |
| validation_2026 | 0.032835 | 0.032922 | +0.000087 | [-0.000018, +0.000195] |
| holdout | 0.038594 | 0.038634 | +0.000040 | [-0.000126, +0.000205] |

The entropic overlay slightly improved 2025 and Jan–Sep 2026 portfolio returns vs UKF+Theta by shrinking an already small allocation. MAE increased in all three out-of-development folds. Every paired interval includes zero. A matched-exposure interpretation and longer independent data would be needed to attribute any P&L difference to predictive skill.

## Path-count sensitivity

273 validation asset-origins per model (every Monday). Nested draws relative to 201 for UKF+Theta. Endpoint error is the largest of the four absolute quantile errors at each origin, in units of origin volatility × sqrt(5), then averaged.

| Paths | Mean absolute MSTE difference (nat) | Probability difference | Endpoint error |
|---:|---:|---:|---:|
| 17 | 0.097 | 0.092 | 0.750 |
| 33 | 0.057 | 0.064 | 0.527 |
| 51 | 0.046 | 0.048 | 0.423 |
| 101 | 0.028 | 0.028 | 0.271 |
| 201 | 0.000 | 0.000 | 0.000 |

51 members met the 0.05 thresholds for entropy and probability, but missed the 0.10 endpoint threshold. Even 101 missed the endpoint threshold. 201 is the shared finite reference. Its self-difference is zero by construction. A stable tail estimate would require an independent, larger reference or repeated independent ensembles. No sample count was selected on November.

## Reproduce

258 public Binance spot archives supplied 5,379 actual daily candles. Each ZIP digest was checked against its published SHA-256. No interpolation. Complete November extension preserved all 1,745 historical posterior/forecast rows per asset/model across nine files (calendar and columns compared, evaluation labels excluded, tolerance 1e-12).

Dependencies in the evaluated environment: numpy 2.3.5, scipy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, filterpy 1.4.5.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python test_eval_metrics.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.research_trajectory_filters --cache data/raw/trajectory_zips --out bench_out/trajectories --holdout --jobs 4
```

The default without `--holdout` reproduces development and validation only. The runner writes individual forecasts, convergence errors, equity and trade ledgers, all statistics and archive hashes. The 50% budget is a target cap. Volatility clustering, inter-asset dependence, short holdout and finite-path tail noise limit inference. The cost assumptions and OHLC history are venue-specific.

[Complete evaluation metrics](TRAJECTORY_FILTER_RESULTS.json) · [Source hashes](TRAJECTORY_FILTER_SOURCES.json) · [Benchmark audit, UBT observer and Kraken techniques](TRAJECTORY_MODEL_NOTES.md) · [Predeclared protocol](TRAJECTORY_FILTER_PROTOCOL.md)

[Follow-up: directional initialization and the trading-entry diagnostics](DIRECTIONAL_PATH_RESULTS.md)

[Follow-up on empirical shock paths, interval calibration and trend-gated risk](TRAJECTORY_REPAIR_RESULTS.md)

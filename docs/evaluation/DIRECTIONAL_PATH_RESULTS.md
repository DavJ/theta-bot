# Does the direction of initial uncertainty improve the five-day forecast?

The largest forecast-sensitive initial direction produced no consistent improvement in interval coverage, probability forecast quality or simulated net returns. The experiment isolates initial-condition uncertainty in the frozen UKF+Theta+MSTE model. Its linearized five-day price variance was driven primarily by shocks arriving **after** the forecast origin.

![Fifty-one modeled BTC paths and the next five observed daily closes for two initializations](DIRECTIONAL_PATH_EXAMPLE.svg)

Each curve uses one five-dimensional starting state and five independent daily innovation vectors. Both panels use the same future shocks for each member. The realized path is overlaid afterward. This is the first November forecast, chosen by calendar date.

## What changes in the forecast?

The original sampler draws a joint Gaussian state with a Cholesky factor of the filtered covariance. The five components are log price, trend, log volatility and the two components of a trailing Theta harmonic. The model updates all five each day. Volatility sets the conditional scale of price and trend innovations. MSTE compares the five-step paths at multiple resolutions after generation. It is insensitive to reflecting every path at once, so the trading decision also uses the fraction of terminal returns above the 32 bp cost hurdle.

The follow-up compares independent initial states, a center and 25 opposite pairs, and two ways to place the pairs more evenly in a selected direction. PCA selects the largest normalized current-state uncertainty. The singular-vector method selects the combination of initial errors with the largest effect on the five future price readouts. For example, an uncertain phase is important to the latter method only insofar as it moves the subsequent price. Other directions and all future process shocks are still sampled. See the [design, normalization and weather source](DIRECTIONAL_PATH_PROTOCOL.md).

## Paired market replay

Three Binance spot assets, same daily states, 51 histories per forecast, same cash ledger, cost assumptions and rules as the original. All dates are reused. The table shows net period returns at the original seed. CRPS scores the terminal predictive distribution in log-return units; smaller is better.

| Initialization | 2025 net | Jan–Sep 2026 net | Nov 1–28 net | November CRPS | November 80% / 95% coverage |
|---|---:|---:|---:|---:|---:|
| Original random | +0.04% | −0.46% | 0.00% | .043925 | 59.4% / 79.7% |
| Paired Gaussian | +0.13% | −0.32% | 0.00% | .044197 | 59.4% / 79.7% |
| Paired + PCA | +0.12% | −0.34% | 0.00% | .044231 | 59.4% / 78.3% |
| Paired + singular vector | +0.27% | −0.35% | 0.00% | .044222 | 59.4% / 78.3% |

For singular vectors vs the original, the primary-seed paired 95% block intervals for CRPS differences include zero in both validations and November. The change reverses sign across the three seeds in each of those periods. Across seeds, singular-vector net returns ranged from −0.47% to +0.27% in 2025 and −0.35% to +0.42% in Jan–Sep 2026. November had just 23 overlapping scored dates across three assets. The original seed and IID sampler reproduced all four previous net period returns at both cost settings to 1e-10.

## Where the forecast and trading rule lose performance

* **Initial vs future uncertainty.** The first-order share of terminal variance from the posterior starting state averaged 3.73% in 2025, 3.77% in Jan–Sep 2026 and 2.51% in November. The rest arises from modeled future innovations in this linearization. These shares describe this model with its chosen process noise.
* **Little directional signal.** In 2025 the absolute deterministic five-day log-price change had median 0.22%, compared with 3.19% for the absolute observed change. In November the corresponding figures were 0.29% and 5.67%. Across the two longer validation blocks the mean absolute terminal error of the deterministic path was slightly larger than predicting zero change (.04574 vs .04551 and .04137 vs .04121). November slightly favored the model (.06015 vs .06227).
* **Entry funnel.** At the primary seed the median probability of clearing costs in November was 45.1% against a median entry threshold of 56.1%. Of 12 Monday asset slots the IID and singular-vector samplers passed zero. In 2025, out of 156 slots, IID passed 17, 13 reached the 1% rebalance band and 13 buys executed. Singular-vector sampling passed 24, 15 reached the band and 15 buys executed. January–September 2026 had 117 slots: 17 / 12 / 12 for IID and 21 / 15 / 15 for singular vectors. A positive target can still be too small to trade. Very low realized exposure reduced both gain and loss.
* **The legacy fusion lost money through a different mechanism.** It fuses one-day signals and holds its long target between entry and exit thresholds. In its November replay eight fills in ETH and BNB produced −34.40 and −41.05 USDT of net P&L respectively, with zero BTC P&L, on a 1,000 USDT account. Reported fees plus spread/slippage totaled 1.07 USDT and are already reflected in the loss. January–September P&L of −143.62 USDT was attributable to BTC −31.32, ETH −53.67 and BNB −58.62 (rounding), with 1.60 USDT of execution costs. Its last execution in that interval was February 12. Attribution uses proceeds minus purchase cost and fees plus final marked inventory.

The raw table includes all four folds, four designs, three seeds, coverage, interval width, score differences and confidence intervals, signal diagnostics, exposure, drawdown and doubled-cost results. No fresh holdout or live orders were used. The result isolates initial perturbations; shock tails, stochastic volatility and the validity of the transition law remain separate model questions.

[All 48 results](DIRECTIONAL_PATH_RESULTS.json) · [Original experiment](TRAJECTORY_FILTER_RESULTS.md)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.research_directional_paths --cache data/raw/trajectory_zips --out bench_out/directions --jobs 4
python -m pytest -q tests/test_directional_paths.py tests/test_trajectory_filters.py
```

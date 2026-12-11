# Offline trajectory experiment — fixed before accessing November returns

Base ef3c114, prior forecast experiment ffbff35. Binance spot daily UTC klines for BTCUSDT,
ETHUSDT and BNBUSDT. Warm up in 2022. Development 2023–24. Validation folds 2025 and
January–September 2026 are previously researched. October is context only (other research
branches exist from October). Reserve November 1–28 inclusive as a single project holdout.
Freeze model, seed, cost and sizing rules before scoring this block. Never select a
replacement winner on November. Exclude predictive outcomes crossing a fold boundary.
A 28-day return annualization and overlapping five-day outcomes have limited precision.
These dates are based on the available project record, not a prospective live trial.

Use the existing 50% momentum policy and existing daily-resolution kalman_fusion signals
scaled to the same three-asset budget. Compare UKF, UKF+Theta, UKF+Theta+MSTE and
EnKF+Theta+MSTE on the portfolio engine, Monday rebalance, 25% asset cap,
daily exits, 10 USDT minimum. Restart with 1000 USDT at each fold, carry only model
history. Fill at the next open. Fee 10 bp, full spread 2 bp, slip 5 bp. Double all three
for execution stress with identical targets. No exchange client.

Fixed daily states: log close, trend, log volatility, optionally real/imaginary parts
of the trailing 20-return Jacobi-mode projection. Use FilterPy 1.4.5. A 51-member
filter ensemble for EnKF is separate from forecast sample size. Simulate positive,
equally weighted, five-step paths with state and process uncertainty. RMS cumulative
log-return paths in origin volatility × sqrt(elapsed days) units; pool contiguous
time bins at widths 1,2,5 and soft Gaussian bandwidths .5,1,2. Include self pairs.
Primary forecast sample 51, seed 20261130. Compare nested 17,33,51,101,201 paths
against 201 on MSTE, terminal probabilities and interval endpoints. Declare practical
agreement at mean absolute differences <= .05 nat, .05 probability, .10 origin
five-day vol for endpoints. The finite reference is not a population limit.

Use probability above round-trip cost for entry/exit/size, hold cash below threshold.
MSTE increases the required probability and decreases size. Compare against identical
UKF+Theta forecasts without entropy. Control for trailing volatility and posterior
covariance separately using development-only fitted error regressions evaluated on
later folds; report held-out error changes, without retuning. Primary candidate is
UKF+Theta+MSTE at 51. Other models are comparisons, not holdout-selected replacements.
Report per-fold realized net return, CAGR, Sharpe, Sortino, close and intraday drawdown,
cost stress, 80/95% coverage/width, forecast volatility vs realized five-day RMS.

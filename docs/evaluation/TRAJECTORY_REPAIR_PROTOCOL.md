# Five-day distribution and decision-rule repairs

Retrospective follow-up. The three assets, UTC daily spot panel, cost assumptions, 51 histories and calendar folds are frozen from the original experiment. All three evaluation periods have been inspected before this experiment. November is a replay. No unexamined five-day block after November 28 is available as of December 1.

## Forecast

Test replacing Gaussian simulation with intact historical five-day forecast-error paths. Propagate the filtered UKF+Theta state deterministically for its five cumulative log-return centers. Save each observed five-day path minus those five original centers, divided by that origin's filtered daily volatility. At close t use the last 252 fully matured origin paths (minimum 126). The newest eligible path ends at t. Subtract the bank's per-step mean to preserve the modeled drift in expectation over the bank. Sort by terminal error and take 51 equal-probability midpoint ranks, keeping all five coordinates together. Reapply today's scale and center. This residual distribution includes errors from dynamics and state estimation together. A simple benchmark uses the same algorithm with zero centers and trailing 20-day RMS. Compare both against the frozen 51-member Gaussian UKF ensemble.

The primary distribution metric is five-day terminal CRPS (smaller is better). Report paired 14-day circular-block intervals on date-level differences across assets, 80/95% coverage and widths, five-day RMS volatility RMSE, and Brier score for exceeding the original 32 bp hurdle. Score only outcomes entirely in their fold.

## Trading

Compare frozen momentum, original UKF+Theta+MSTE gate, the identical gate with empirical UKF paths, legacy Kalman fusion, and fusion restricted to a positive completed 30-day return. For an alternative allocation, use existing momentum for direction and reduce an asset's target by half when its predicted five-day 10th-percentile loss is above its own previous 252-date 80th percentile (minimum 126). Compare this risk rule with the identical rule using trailing 20-day volatility and with a constant 90% of the momentum target. The last is a nominal exposure control; report actual mean exposure. Use the same Monday rebalancing, daily exits, lagged execution and base/doubled fees, spread and slippage for every policy. Keep thresholds fixed regardless of results.

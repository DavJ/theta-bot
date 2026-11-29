# Forecast ensembles: fixed first experiment

Date: 2026-11-29. Status: offline diagnostic protocol, fixed before inspecting
this experiment's results. Existing 2025/2026 history is already research-used;
this is not a new confirmatory lockbox. No candidate selection or live settings.

## Question and scope

Does agreement between five existing next-day return forecasts represent the
uncertainty of the actual next-day outcome? Compare agreement alone with
ensembles that include their previously observed, shared forecast errors.
This first experiment forecasts one completed UTC day, not a multiday path.
It does not claim to perturb a full market dynamical system as weather models do.

## Frozen construction

- Use the unchanged theta, momentum, EMA, breakout and range-reversion scores
  and `calibrate_and_fuse` from `spot_bot/strategies/forecast_fusion.py`.
- Build daily inputs directly with `MultiStrategy._daily_models`; their labels
  are the UTC midnight at which the preceding day's close becomes available.
  Fit each forecast only against already completed next-day outcomes.
- Keep the control forecast separate from 50 ensemble members. Equal source
  weights; ten copies per source for the agreement comparator. Seed 20261129,
  keyed to forecast date so extending a dataset cannot change earlier draws.
- Compute innovations in log-return space. For a forecast issued at t, the
  latest allowed residual is the forecast issued at t-1 and realized at t.
  Require 60 complete joint error vectors within the preceding 60 calendar days.
- Reuse the same sampled historical dates for all source errors. Never treat
  five correlated models or 50 draws as 50 independent observations of truth.
- Four fixed distributions: `agreement_only` (five point forecasts repeated),
  `source_residual` (source forecast plus its sampled historical error),
  `fusion_residual` (Kalman forecast plus its sampled historical error), and
  `historical_returns` (same-date samples of past realized daily log returns).
  Residual distributions implicitly correct past bias. No additional Kalman
  posterior variance is added: the realized errors already include estimation
  uncertainty. Distribution stationarity over 60 days is an assumption.

## Verification and reporting

Evaluate all methods on identical matured forecast origins, separately for
2025 and January–September 2026. Report CRPS (empirical CDF), Brier score for
growth and for return exceeding fixed first-order round-trip costs, 80%/95%
interval coverage and width, ensemble-mean MSE, spread/error ratio, and
probability reliability bins with counts. Finite 50-member sampling limits
tail resolution. Do not interpret spread divided by sqrt(50) as outcome risk.

For CRPS differences against historical returns, report a paired circular
14-day block bootstrap, 2,000 replicates, fixed seed. These are descriptive
intervals for reused history and not a correction for all prior model trials.
Do not tune parameters, source weights or trading thresholds from these results.

Use official Binance BTCUSDT hourly monthly archives for January 2022 through
September 2026, with the existing SHA-256/provenance checks. Preserve and report
the source's declared missing hour; require the last hour of each UTC day so
an earlier hourly close cannot silently substitute for the daily close.
Exclude unfinished outcomes and report boundary dates. Never substitute the
bundled simulated dataset for market evidence.

This experiment measures forecast quality. Costs define one probability event;
there is no portfolio replay, P&L claim, or change to exchange execution.

## UBT applicability

The transferable method is uncertainty propagation and observable validation.
Each UBT realization must satisfy the single-field, biquaternion, tetrad and
constraint assumptions and derive its own metric from that realization.
Compare gravitational observables after identifying events and gauge freedom;
neither ensemble agreement nor an averaged metric derives gravity, selects
an action, or establishes the origin of quantum probabilities.

## Sources

- [ECMWF ensemble construction](https://confluence.ecmwf.int/spaces/FUG/pages/673550376/Section+2A.1.2.1+Medium+Range+Ensemble+forecasts)
- [ECMWF forecast evaluation, spread and error](https://www.ecmwf.int/sites/default/files/elibrary/092023/81389-evaluation-of-ecmwf-forecasts-including-the-2023-upgrade.pdf)
- [Gneiting and Raftery (2007), proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

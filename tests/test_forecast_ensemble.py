"""Causality, shared-error risk, score correctness and data-contract tests."""
import numpy as np
import pandas as pd
import pytest

from spot_bot.research.forecast_ensemble import (
    EnsembleConfig, paired_crps_interval, predictive_ensembles, score_members,
)


def fixture(n=250):
    rng = np.random.default_rng(902)
    index = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .02, n))), index=index)
    forecasts = pd.DataFrame(0., index=index, columns=["a", "b", "fused_return"])
    return close, forecasts


def test_future_outcomes_and_forecasts_cannot_change_earlier_ensembles():
    close, forecasts = fixture()
    full = predictive_ensembles(forecasts, close, ("a", "b"))
    prefix = predictive_ensembles(forecasts.iloc[:170], close.iloc[:170], ("a", "b"))
    altered_close, altered_forecasts = close.copy(), forecasts.copy()
    altered_close.iloc[170:] *= np.exp(np.linspace(1, 2, len(close) - 170))
    altered_forecasts.iloc[170:] = .3
    changed = predictive_ensembles(altered_forecasts, altered_close, ("a", "b"))
    for name in full.members:
        pd.testing.assert_frame_equal(full.members[name].iloc[:170], prefix.members[name])
        pd.testing.assert_frame_equal(full.members[name].iloc[:170], changed.members[name].iloc[:170])
    assert full.history_count.iloc[59] == 59
    assert full.members["fusion_residual"].iloc[:60].isna().all().all()
    assert full.last_observation.iloc[60] == close.index[60]


def test_agreement_does_not_remove_shared_unpredictable_error():
    close, forecasts = fixture()
    result = predictive_ensembles(forecasts, close, ("a", "b"))
    assert result.members["agreement_only"].iloc[60:].to_numpy().var() == 0
    assert (result.members["source_residual"].iloc[60:].var(axis=1) > 0).all()
    pd.testing.assert_frame_equal(result.members["source_residual"], result.members["fusion_residual"])
    pd.testing.assert_frame_equal(result.members["fusion_residual"], result.members["historical_returns"])


def test_adding_duplicate_sources_does_not_shrink_outcome_uncertainty():
    close, forecasts = fixture()
    single = predictive_ensembles(forecasts, close, ("a",))
    duplicate = predictive_ensembles(forecasts, close, ("a", "b"))
    pd.testing.assert_frame_equal(single.members["source_residual"], duplicate.members["source_residual"])


def test_scores_match_pairwise_definition_and_hand_computed_probabilities():
    index = pd.date_range("2025-01-01", periods=1, tz="UTC")
    x = np.array([-.02, -.01, .01, .02])
    scores = score_members(pd.DataFrame([x], index=index), pd.Series([.015], index=index), cost=.012)
    expected = np.abs(x - .015).mean() - .5 * np.abs(x[:, None] - x).mean()
    assert scores.crps.iloc[0] == pytest.approx(expected)
    assert scores.p_up.iloc[0] == .5
    assert scores.p_above_cost.iloc[0] == .25
    assert scores.brier_up.iloc[0] == .25
    assert scores.coverage80.iloc[0]


@pytest.mark.parametrize("change", ["gap", "duplicates", "unaligned", "not_midnight", "infinity", "minus_one"])
def test_invalid_daily_contract_is_rejected(change):
    close, forecasts = fixture()
    if change == "gap":
        close, forecasts = close.drop(close.index[20]), forecasts.drop(forecasts.index[20])
    elif change == "duplicates":
        close.index = close.index.where(np.arange(len(close)) != 20, close.index[19])
        forecasts.index = close.index
    elif change == "unaligned":
        forecasts.index = forecasts.index + pd.Timedelta("1h")
    elif change == "not_midnight":
        close.index = close.index + pd.Timedelta("1h")
        forecasts.index = close.index
    else:
        forecasts.iloc[20, 0] = np.inf if change == "infinity" else -1.
    with pytest.raises(ValueError):
        predictive_ensembles(forecasts, close, ("a", "b"))


def test_incomplete_residual_window_is_not_silently_reused():
    close, forecasts = fixture()
    forecasts.iloc[100] = np.nan
    result = predictive_ensembles(forecasts, close, ("a", "b"))
    assert result.members["source_residual"].iloc[101:161].isna().all().all()
    assert result.members["source_residual"].iloc[161].notna().all()


def test_block_bootstrap_keeps_exact_pairing():
    index = pd.date_range("2025-01-01", periods=60, tz="UTC")
    baseline = pd.DataFrame({"crps": np.linspace(1, 2, 60)}, index=index)
    result = paired_crps_interval(baseline - .1, baseline)
    assert result["mean_difference"] == pytest.approx(-.1)
    assert result["ci95"] == pytest.approx([-.1, -.1])


@pytest.mark.parametrize("kwargs", [{"members": 1}, {"residual_days": 0}, {"seed": -1}, {"members": 2.5}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        EnsembleConfig(**kwargs)

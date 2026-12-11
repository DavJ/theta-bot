import numpy as np
import pandas as pd
import pytest

from scripts.research_trajectory_repairs import asset_forecasts
from spot_bot.research.empirical_paths import BANK_SIZE, MIN_BANK, MEMBERS, historical_paths, risk_multiplier
from spot_bot.research.trajectory_filters import HORIZON


def test_whole_paths_have_matured_and_keep_their_coordinates():
    # Build the reference one complete observed path at a time.
    n = 300
    rng = np.random.default_rng(42)
    levels = rng.normal(0, .02, n).cumsum()
    centers = rng.normal(0, .001, (n, HORIZON))
    scales = rng.uniform(.01, .04, n)
    errors = []
    for t in range(n - BANK_SIZE - HORIZON, n - HORIZON):
        path = levels[t + 1:t + 1 + HORIZON] - levels[t]
        errors.append((path - centers[t]) / scales[t])
    errors -= np.mean(errors, axis=0)
    ordered = sorted(errors, key=lambda x: x[-1])
    expected = [centers[-1] + scales[-1] * ordered[int((i + .5) * BANK_SIZE / MEMBERS)]
                for i in range(MEMBERS)]
    np.testing.assert_allclose(historical_paths(levels, centers, scales), expected)
    # Forecasts made between the last matured origin and today are unavailable as residuals.
    centers[-HORIZON:-1] = 100
    np.testing.assert_allclose(historical_paths(levels, centers, scales), expected)
    with pytest.raises(ValueError):
        historical_paths(levels[:MIN_BANK], centers[:MIN_BANK], scales[:MIN_BANK])


def test_future_price_shock_changes_labels_only_at_prior_origins():
    idx = pd.date_range("2022-01-01", periods=195, tz="UTC")
    close = pd.Series(100 * np.exp(np.random.default_rng(91).normal(0, .02, len(idx)).cumsum()), idx)
    altered = close.copy()
    altered.iloc[-4:] *= 2.
    original = asset_forecasts(("BTCUSDT", close))
    shifted = asset_forecasts(("BTCUSDT", altered))
    known = original.index < idx[-4]
    labels = ["actual", "actual_rms", "crps"]
    pd.testing.assert_frame_equal(original.loc[known].drop(columns=labels), shifted.loc[known].drop(columns=labels))
    assert not original.loc[known, "actual"].equals(shifted.loc[known, "actual"])


def test_risk_cut_compares_to_prior_days():
    risk = pd.Series(np.zeros(130))
    risk.iloc[103:129] = 2.
    risk.iloc[-1] = 1.
    # Including today's reading would shift the quantile up to today's value.
    assert risk.iloc[:-1].quantile(.8) < risk.iloc[-1] <= risk.quantile(.8)
    assert risk_multiplier(risk).iloc[-1] == .5

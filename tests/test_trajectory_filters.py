import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from scripts.research_trajectory_filters import calibration, fold_forecasts
from spot_bot.research.trajectory_filters import (
    check_covariance, conviction, describe, posteriors, simulate_paths, trajectory_entropy)


def prices(n=170):
    rng = np.random.default_rng(42)
    return pd.Series(150*np.exp(rng.normal(0, .02, n).cumsum()),
                     index=pd.date_range("2024-09-01", periods=n, tz="UTC"))


@pytest.mark.parametrize("kind,theta", [("ukf", False), ("ukf", True), ("enkf", True)])
def test_posterior_prefix_and_replay(kind, theta):
    close = prices()
    cut = 120
    changed = close.copy()
    changed.iloc[cut:] *= np.linspace(2, 4, len(close)-cut)
    state_before = np.random.get_state()
    def fit(series):
        return posteriors(series, kind=kind, theta=theta, seed=65)
    a, b = fit(close.iloc[:cut]), fit(changed)
    for (date, x, cov), (other, y, cov2) in zip(a, b):
        assert date == other
        np.testing.assert_allclose(x, y, atol=1e-12)
        np.testing.assert_allclose(cov, cov2, atol=1e-12)
        assert np.linalg.eigvalsh(cov).min() > 0
    np.testing.assert_array_equal(np.random.get_state()[1], state_before[1])
    assert np.random.get_state()[2:] == state_before[2:]
    _, x, cov = a[-1]
    p = simulate_paths(x, cov, np.log(close.iloc[cut-1]), 17, 7)
    np.testing.assert_allclose(p, simulate_paths(x, cov, np.log(close.iloc[cut-1]), 201, 7)[:17])
    assert np.std(p[:, -1]) > 0


def test_full_path_positive_kernel_and_resolution():
    paths = np.array([[0, 0, 0, 0, 0], [1, -1, 1, -1, 0.]])
    weights = np.array([.3, .7])
    distance2 = np.mean(paths[1]**2 / np.arange(1, 6))
    expected = -np.log(.3**2 + .7**2 + 2*.3*.7*np.exp(-distance2/2))
    ent = trajectory_entropy(paths, 1., weights, widths=(1,), deltas=(1.,2.))
    assert ent[0, 0] == pytest.approx(expected)
    assert 0 < ent[0, 1] < ent[0, 0]
    profile = trajectory_entropy(paths, 1., weights)
    assert (profile[0] >= profile[1] - 1e-14).all()
    assert (profile[1] >= profile[2] - 1e-14).all()
    np.testing.assert_allclose(ent, trajectory_entropy(-3*paths, 3., weights, (1,), (1.,2.)))
    assert np.max(np.abs(trajectory_entropy(np.ones((51, 5)), 1.))) < 1e-12
    with pytest.raises(ValueError):
        trajectory_entropy(paths, 1., [-.1, 1.1])
    with pytest.raises(np.linalg.LinAlgError):
        check_covariance(np.array([[1., 2.], [2., 1.]]))


def test_prediction_interval_and_volatility_calibration():
    # Calibrated known Gaussian random walk, independent realized paths.
    rng = np.random.default_rng(710)
    paths = rng.normal(0, .02, (3000, 5)).cumsum(axis=1)
    # Quantiles/volatility come from exactly the production path summarizer.
    f = describe(paths[:500], .02)
    realized = paths[500:]
    frame = pd.DataFrame([f]*len(realized))
    frame["actual"] = realized[:, -1]
    frame["actual_rms"] = np.sqrt(np.mean(np.diff(realized, prepend=0., axis=1)**2, axis=1))
    frame["trailing_rms"] = .02
    scores = calibration(frame)
    for level in (.80, .95):
        assert scores[f"coverage{round(100*level)}"] == pytest.approx(level, abs=.05)
    assert f["rms"] == pytest.approx(.02, abs=.002)
    assert f["hi95"] == pytest.approx(norm.ppf(.975)*np.sqrt(5)*.02, abs=.02)


def test_targets_and_purged_fold_boundaries():
    f = pd.DataFrame({"p_gain": [.50,.55,.65,.95], "entropy": [1.]*4})
    base, mste = conviction(f, False), conviction(f, True)
    assert base.iloc[0] == mste.iloc[0] == 0
    assert base.iloc[1] > mste.iloc[1] == 0
    assert 0 < mste.iloc[2] < base.iloc[2]
    assert (mste.between(0, 1)).all()
    dates = pd.date_range("2024-12-24", "2025-01-03", tz="UTC")
    frame = pd.DataFrame(index=dates)
    assert fold_forecasts(frame, "development").index[-1] == pd.Timestamp("2024-12-26", tz="UTC")
    assert fold_forecasts(frame, "validation_2025").index[0] == pd.Timestamp("2025-01-01", tz="UTC")

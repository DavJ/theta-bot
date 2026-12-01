import numpy as np
import pytest
from scipy.special import ndtr

from scripts.research_directional_paths import crps
from spot_bot.research.directional_paths import forecast_designs, initial_designs, leading_axis, sensitivity
from spot_bot.research.trajectory_filters import HORIZON, simulate_paths, transition, volatility


def example():
    x = np.array([4.3, .0007, np.log(.023), .3, -.14])
    root = np.diag([.001, .002, .09, .1, .2])
    root[2, 1] = .012
    return x, root @ root.T


def test_singular_path_metric_matches_direct_perturbations():
    x, p = example()
    root = np.linalg.cholesky(p)
    readout, share = sensitivity(x, p)
    assert 0 < share < 1
    v = leading_axis(readout)
    eps = 1e-4
    a, b = x + eps*(root@v), x - eps*(root@v)
    observed = []
    for k in range(1, HORIZON+1):
        a, b = transition(a), transition(b)
        observed.append((a[0]-b[0])/(2*eps*volatility(x)*np.sqrt(k)))
    np.testing.assert_allclose(observed, readout @ v, atol=1e-7)
    assert np.linalg.norm(readout @ v) == pytest.approx(np.linalg.norm(readout, 2))


def test_pairs_and_stratification_preserve_all_coordinates():
    x, p = example()
    root = np.linalg.cholesky(p)
    rng = np.random.default_rng(16)
    raw = rng.standard_normal((51, len(x)))
    designs, _ = initial_designs(x, p, raw, rng)
    direction = leading_axis(sensitivity(x, p)[0])
    offset = np.linalg.solve(root, (designs["sv"]-x).T).T
    np.testing.assert_allclose(np.sort(ndtr(offset @ direction)), (np.arange(51)+.5)/51, atol=1e-11)
    assert np.linalg.matrix_rank(offset) == len(x)
    for name in ("paired", "pca", "sv"):
        np.testing.assert_allclose(designs[name][:25]+designs[name][25:50], np.tile(2*x, (25, 1)))
        np.testing.assert_array_equal(designs[name][-1], x)


def test_paired_forcing_reproduces_original_mc():
    x, p = example()
    paths, _ = forecast_designs(x, p, x[0], [1, 2])
    np.testing.assert_array_equal(paths["iid"], simulate_paths(x, p, x[0], 51, [1, 2]))
    for key in ("paired", "pca", "sv"):
        # The central member gets exactly the same process shocks in all three.
        np.testing.assert_array_equal(paths[key][-1], paths["paired"][-1])
    y = .02
    terminal = paths["iid"][:, -1]
    direct = np.abs(terminal-y).mean() - .5*np.abs(terminal[:, None]-terminal).mean()
    assert crps(terminal, y) == pytest.approx(direct)

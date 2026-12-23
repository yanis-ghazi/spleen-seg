import numpy as np
import pytest

from spleenseg.metrics import bootstrap_ci, dice, hd95, paired_comparison


def cube(shape=(40, 40, 40), start=(10, 10, 10), size=10):
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(s, s + size) for s in start)] = True
    return mask


def test_dice_known_cases():
    a = cube()
    assert dice(a, a) == 1.0
    assert dice(a, ~a) == 0.0
    half = cube(size=10).copy()
    half[:, :, 15:] = False
    assert dice(half, a) == pytest.approx(2 * 500 / (500 + 1000))


def test_dice_empty_conventions():
    empty = np.zeros((5, 5, 5), dtype=bool)
    assert dice(empty, empty) == 1.0
    assert dice(empty, cube((5, 5, 5), (1, 1, 1), 2)) == 0.0


def test_hd95_identical_is_zero():
    a = cube()
    assert hd95(a, a, (1.0, 1.0, 1.0)) == 0.0


def test_hd95_translated_cube_equals_shift():
    a, b = cube(start=(10, 10, 10)), cube(start=(13, 10, 10))
    assert hd95(a, b, (2.0, 2.0, 2.0)) == pytest.approx(6.0)


def test_hd95_respects_anisotropic_spacing():
    a, b = cube(start=(10, 10, 10)), cube(start=(10, 10, 12))
    assert hd95(a, b, (1.0, 1.0, 3.0)) == pytest.approx(6.0)
    assert hd95(a, b, (1.0, 1.0, 1.0)) == pytest.approx(2.0)


def test_hd95_empty_cases():
    empty = np.zeros((10, 10, 10), dtype=bool)
    assert hd95(empty, empty, (1, 1, 1)) == 0.0
    assert np.isnan(hd95(empty, cube((10, 10, 10), (2, 2, 2), 3), (1, 1, 1)))


def test_bootstrap_ci_properties():
    values = np.random.default_rng(0).normal(0.9, 0.05, 30)
    mean, low, high = bootstrap_ci(values, n_boot=2000, seed=1)
    assert low < mean < high
    assert bootstrap_ci(values, n_boot=2000, seed=1) == (mean, low, high)
    wide = bootstrap_ci(values[:6], n_boot=2000, seed=1)
    assert (wide[2] - wide[1]) > (high - low)


def test_bootstrap_constant_values():
    mean, low, high = bootstrap_ci([0.8] * 6, n_boot=500)
    assert mean == low == high == pytest.approx(0.8)


def test_bootstrap_ignores_nan():
    mean, _, _ = bootstrap_ci([1.0, 3.0, np.nan], n_boot=200)
    assert mean == pytest.approx(2.0)


def test_paired_comparison_detects_shift():
    reference = np.array([0.80, 0.82, 0.78, 0.85, 0.81, 0.79])
    result = paired_comparison(reference, reference + 0.05, n_boot=2000)
    assert result["mean_diff"] == pytest.approx(0.05)
    assert result["ci_low"] > 0
    assert result["n"] == 6
    assert result["wilcoxon_p"] == pytest.approx(0.03125)


def test_paired_comparison_drops_undefined_pairs():
    result = paired_comparison([1.0, np.nan, 3.0], [2.0, 5.0, 4.0], n_boot=200)
    assert result["n"] == 2
    assert result["mean_diff"] == pytest.approx(1.0)

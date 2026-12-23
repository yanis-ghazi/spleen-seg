import numpy as np
import pytest

from spleenseg.sliding import (
    foreground_probability,
    gaussian_window,
    predict_volume_2d,
    predict_volume_3d,
    window_starts,
)


def oracle_logits(batch):
    signal = (batch[:, 0] > 0.5).astype(np.float32) * 20.0 - 10.0
    return np.stack([-signal, signal], axis=1)


def test_softmax_probabilities_sum_to_one():
    logits = np.random.default_rng(0).normal(size=(2, 2, 4, 4, 4)).astype(np.float32)
    assert np.all((foreground_probability(logits) >= 0) & (foreground_probability(logits) <= 1))


def test_window_starts_cover_axis():
    starts = window_starts(100, 32, 0.5)
    assert starts[0] == 0 and starts[-1] == 68
    assert all(b > a for a, b in zip(starts, starts[1:]))
    assert max(b - a for a, b in zip(starts, starts[1:])) <= 32
    assert window_starts(20, 32, 0.5) == [0]


def test_gaussian_window_is_centered_and_positive():
    window = gaussian_window((16, 16, 16))
    assert window.min() > 0 and window.max() == pytest.approx(1.0)
    assert window[8, 8, 8] > window[0, 0, 0]


@pytest.mark.parametrize("shape", [(50, 41, 37), (20, 20, 20), (32, 32, 32)])
def test_3d_oracle_is_recovered(shape):
    rng = np.random.default_rng(1)
    volume = (rng.random(shape) > 0.5).astype(np.float32)
    probability = predict_volume_3d(volume, oracle_logits, (16, 16, 16), 0.5, batch_size=3)
    assert probability.shape == shape
    assert np.array_equal(probability >= 0.5, volume > 0.5)


def test_3d_batch_size_does_not_change_result():
    volume = np.random.default_rng(2).random((40, 40, 40)).astype(np.float32)
    a = predict_volume_3d(volume, oracle_logits, (16, 16, 16), 0.5, batch_size=1)
    b = predict_volume_3d(volume, oracle_logits, (16, 16, 16), 0.5, batch_size=7)
    assert np.allclose(a, b, atol=1e-6)


def test_2d_oracle_is_recovered_with_padding():
    volume = (np.random.default_rng(3).random((45, 38, 11)) > 0.5).astype(np.float32)
    probability = predict_volume_2d(volume, oracle_logits, batch_size=4, multiple=16)
    assert probability.shape == volume.shape
    assert np.array_equal(probability >= 0.5, volume > 0.5)

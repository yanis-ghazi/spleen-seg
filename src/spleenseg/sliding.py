from itertools import product

import numpy as np


def foreground_probability(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp[:, 1] / exp.sum(axis=1)


def gaussian_window(roi, sigma_scale=0.125):
    axes = [
        np.exp(-0.5 * ((np.arange(n) - (n - 1) / 2) / (sigma_scale * n)) ** 2)
        for n in roi
    ]
    window = axes[0]
    for axis in axes[1:]:
        window = np.multiply.outer(window, axis)
    return np.clip(window / window.max(), 1e-4, None).astype(np.float32)


def window_starts(size, roi, overlap):
    if size <= roi:
        return [0]
    step = max(1, int(roi * (1.0 - overlap)))
    starts = list(range(0, size - roi + 1, step))
    if starts[-1] != size - roi:
        starts.append(size - roi)
    return starts


def predict_volume_3d(volume, predict_fn, roi, overlap=0.5, batch_size=2):
    original = volume.shape
    padded_shape = tuple(max(s, r) for s, r in zip(original, roi))
    pads = [(0, p - s) for s, p in zip(original, padded_shape)]
    padded = np.pad(volume, pads, mode="constant") if any(p[1] for p in pads) else volume

    coords = list(
        product(*[window_starts(s, r, overlap) for s, r in zip(padded_shape, roi)])
    )
    weights = gaussian_window(roi)
    accumulator = np.zeros(padded_shape, dtype=np.float32)
    normaliser = np.zeros(padded_shape, dtype=np.float32)

    for start in range(0, len(coords), batch_size):
        chunk = coords[start : start + batch_size]
        slices = [tuple(slice(c, c + r) for c, r in zip(co, roi)) for co in chunk]
        batch = np.stack([padded[sl] for sl in slices])[:, None].astype(np.float32)
        probability = foreground_probability(predict_fn(batch))
        for sl, p in zip(slices, probability):
            accumulator[sl] += p * weights
            normaliser[sl] += weights

    result = accumulator / normaliser
    return result[tuple(slice(0, s) for s in original)]


def predict_volume_2d(volume, predict_fn, batch_size=16, multiple=16, axis=2):
    moved = np.moveaxis(volume, axis, 0)
    depth, height, width = moved.shape
    padded = np.pad(
        moved, ((0, 0), (0, -height % multiple), (0, -width % multiple)), mode="constant"
    )
    output = np.empty(padded.shape, dtype=np.float32)
    for start in range(0, depth, batch_size):
        batch = padded[start : start + batch_size][:, None].astype(np.float32)
        output[start : start + batch_size] = foreground_probability(predict_fn(batch))
    return np.moveaxis(output[:, :height, :width], 0, axis)

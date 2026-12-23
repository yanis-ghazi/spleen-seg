import numpy as np
from scipy import ndimage, stats

_STRUCTURE = ndimage.generate_binary_structure(3, 1)


def dice(pred, gt):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / total)


def _surface(mask):
    return mask & ~ndimage.binary_erosion(mask, structure=_STRUCTURE, border_value=0)


def _crop_to_union(a, b, margin=1):
    indices = np.nonzero(a | b)
    box = tuple(
        slice(max(int(i.min()) - margin, 0), int(i.max()) + margin + 1) for i in indices
    )
    return a[box], b[box]


def hd95(pred, gt, spacing):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float("nan")
    pred, gt = _crop_to_union(pred, gt)
    surface_pred, surface_gt = _surface(pred), _surface(gt)
    to_gt = ndimage.distance_transform_edt(~surface_gt, sampling=spacing)[surface_pred]
    to_pred = ndimage.distance_transform_edt(~surface_pred, sampling=spacing)[surface_gt]
    return float(max(np.percentile(to_gt, 95), np.percentile(to_pred, 95)))


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0, statistic=np.mean):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_boot, values.size))
    resampled = statistic(values[draws], axis=1)
    low, high = np.percentile(resampled, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(statistic(values)), float(low), float(high)


def paired_comparison(reference, candidate, n_boot=10000, alpha=0.05, seed=0):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    keep = ~(np.isnan(reference) | np.isnan(candidate))
    diff = candidate[keep] - reference[keep]
    mean, low, high = bootstrap_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)
    try:
        p_value = float(stats.wilcoxon(diff).pvalue)
    except ValueError:
        p_value = float("nan")
    return {
        "n": int(diff.size),
        "mean_diff": mean,
        "ci_low": low,
        "ci_high": high,
        "wilcoxon_p": p_value,
    }


def describe(values, n_boot=10000, seed=0):
    values = np.asarray(values, dtype=float)
    valid = values[~np.isnan(values)]
    mean, low, high = bootstrap_ci(valid, n_boot=n_boot, seed=seed)
    return {
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "median": float(np.median(valid)) if valid.size else float("nan"),
        "min": float(valid.min()) if valid.size else float("nan"),
        "max": float(valid.max()) if valid.size else float("nan"),
        "n": int(valid.size),
        "n_undefined": int(values.size - valid.size),
    }

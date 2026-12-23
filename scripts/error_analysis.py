import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage, stats

from spleenseg.pipeline import zooms_from_affine
from spleenseg.splits import image_path, label_path

BINS = np.linspace(0.0, 1.0, 11)
MODELS = ("unet2d", "unet3d")


def canonical(path):
    img = nib.as_closest_canonical(nib.load(str(path)))
    return img.get_fdata(dtype=np.float32), zooms_from_affine(img.affine)


def slice_errors(pred, gt, zooms):
    voxel_ml = float(np.prod(zooms)) / 1000.0
    present = np.nonzero(gt.reshape(-1, gt.shape[2]).any(axis=0))[0]
    low, high = present.min(), present.max()
    rows = []
    for z in range(gt.shape[2]):
        g, p = gt[:, :, z], pred[:, :, z]
        if not g.any() and not p.any():
            continue
        total = g.sum() + p.sum()
        rows.append(
            {
                "z_norm": (z - low) / max(high - low, 1),
                "dice": 2.0 * np.logical_and(g, p).sum() / total if total else 1.0,
                "gt_voxels": int(g.sum()),
                "fp_ml": float((p & ~g).sum()) * voxel_ml,
                "fn_ml": float((g & ~p).sum()) * voxel_ml,
            }
        )
    return rows


def contrast_features(hu, gt, zooms):
    distance = ndimage.distance_transform_edt(~gt, sampling=zooms)
    ring = (distance > 2.0) & (distance <= 12.0) & (hu > -200)
    inside = float(hu[gt].mean())
    outside = float(hu[ring].mean()) if ring.any() else float("nan")
    return inside, inside - outside


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/Task09_Spleen"))
    parser.add_argument("--results", type=Path, default=Path("results/test"))
    parser.add_argument("--variant", default="lcc")
    parser.add_argument("--worst", type=int, default=3)
    args = parser.parse_args()

    with open(args.results / "per_patient.csv") as handle:
        table = [r for r in csv.DictReader(handle) if r["variant"] == args.variant]
    models = [m for m in MODELS if any(r["model"] == m for r in table)]
    patients = sorted({r["patient"] for r in table})
    metrics = {(r["model"], r["patient"]): r for r in table}
    figures = args.results / "figures"
    figures.mkdir(exist_ok=True)

    features, slice_rows, cache = {}, [], {}
    for pid in patients:
        hu, zooms = canonical(image_path(args.root, pid))
        gt = canonical(label_path(args.root, pid))[0] > 0.5
        mean_hu, contrast = contrast_features(hu, gt, zooms)
        features[pid] = {
            "gt_volume_ml": float(gt.sum()) * float(np.prod(zooms)) / 1000.0,
            "spleen_mean_hu": mean_hu,
            "contrast_hu": contrast,
            "slice_thickness_mm": float(zooms[2]),
        }
        cache[pid] = (hu, gt, zooms)
        for model in models:
            pred_path = args.results / "predictions" / model / args.variant / f"{pid}.nii.gz"
            pred = canonical(pred_path)[0] > 0.5
            for row in slice_errors(pred, gt, zooms):
                slice_rows.append({"patient": pid, "model": model, **row})
            components = ndimage.label(pred)[1]
            features[pid][f"{model}_components"] = int(components)

    with open(args.results / "patient_features.csv", "w", newline="") as handle:
        names = ["patient", *next(iter(features.values())).keys(), *[f"{m}_{k}" for m in models for k in ("dice", "hd95_mm")]]
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for pid in patients:
            row = {"patient": pid, **features[pid]}
            for m in models:
                row[f"{m}_dice"] = float(metrics[(m, pid)]["dice"])
                row[f"{m}_hd95_mm"] = float(metrics[(m, pid)]["hd95_mm"])
            writer.writerow(row)

    with open(args.results / "slice_errors.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(slice_rows[0]))
        writer.writeheader()
        writer.writerows(slice_rows)

    correlations = []
    for m in models:
        dice_values = [float(metrics[(m, p)]["dice"]) for p in patients]
        for feature in ("gt_volume_ml", "contrast_hu", "slice_thickness_mm"):
            values = [features[p][feature] for p in patients]
            rho, p_value = stats.spearmanr(values, dice_values)
            correlations.append({"model": m, "feature": feature, "n": len(patients), "spearman_rho": rho, "p_value": p_value})
    with open(args.results / "correlations.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(correlations[0]))
        writer.writeheader()
        writer.writerows(correlations)

    pole_rows = []
    for m in models:
        shares = []
        for pid in patients:
            rows = [r for r in slice_rows if r["model"] == m and r["patient"] == pid]
            error = np.array([r["fp_ml"] + r["fn_ml"] for r in rows])
            position = np.array([r["z_norm"] for r in rows])
            if error.sum() == 0:
                continue
            at_pole = (position < 0.15) | (position > 0.85)
            shares.append(float(error[at_pole].sum() / error.sum()))
        pole_rows.append({"model": m, "patients_with_errors": len(shares), "mean_share_of_error_volume_in_outer_15pct_each_pole_or_beyond": float(np.mean(shares)) if shares else float("nan")})
    with open(args.results / "pole_summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pole_rows[0]))
        writer.writeheader()
        writer.writerows(pole_rows)

    colors = {"unet2d": "#7a7a7a", "unet3d": "#1f6f8b"}

    order = sorted(patients, key=lambda p: float(metrics[(models[-1], p)]["dice"]))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, pid in enumerate(order):
        values = [float(metrics[(m, pid)]["dice"]) for m in models]
        ax.plot([i] * len(values), values, color="#c9c9c9", zorder=1)
        for m, v in zip(models, values):
            ax.scatter(i, v, color=colors[m], zorder=2, label=m if i == 0 else None)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_ylabel("Dice")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "dice_per_patient.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, feature in zip(axes, ("gt_volume_ml", "contrast_hu", "slice_thickness_mm")):
        for m in models:
            ax.scatter([features[p][feature] for p in patients], [float(metrics[(m, p)]["dice"]) for p in patients], color=colors[m], label=m)
        ax.set_xlabel(feature)
    axes[0].set_ylabel("Dice")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "dice_vs_features.png", dpi=160)
    plt.close(fig)

    centers = (BINS[:-1] + BINS[1:]) / 2
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m in models:
        per_patient = []
        for pid in patients:
            rows = [r for r in slice_rows if r["model"] == m and r["patient"] == pid and 0 <= r["z_norm"] <= 1]
            profile = []
            for low, high in zip(BINS[:-1], BINS[1:]):
                chunk = [r["fp_ml"] + r["fn_ml"] for r in rows if low <= r["z_norm"] < high or (high == 1.0 and r["z_norm"] == 1.0)]
                profile.append(np.sum(chunk) if chunk else 0.0)
            per_patient.append(profile)
        per_patient = np.array(per_patient)
        mean, sd = per_patient.mean(axis=0), per_patient.std(axis=0)
        ax.plot(centers, mean, color=colors[m], label=m)
        ax.fill_between(centers, np.maximum(mean - sd, 0), mean + sd, color=colors[m], alpha=0.15)
    ax.set_xlabel("position along the spleen, inferior pole (0) to superior pole (1)")
    ax.set_ylabel("FP + FN volume per bin (mL)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "error_by_position.png", dpi=160)
    plt.close(fig)

    reference = models[-1]
    worst = sorted(patients, key=lambda p: float(metrics[(reference, p)]["dice"]))[: args.worst]
    fig, axes = plt.subplots(2, len(worst), figsize=(3.2 * len(worst), 5.2), squeeze=False, gridspec_kw={"height_ratios": [3, 1.3]})
    for col, pid in enumerate(worst):
        hu, gt, zooms = cache[pid]
        pred = canonical(args.results / "predictions" / reference / args.variant / f"{pid}.nii.gz")[0] > 0.5
        error = np.logical_xor(pred, gt)
        z = int(np.argmax(error.sum(axis=(0, 1)))) if error.any() else int(np.argmax(gt.sum(axis=(0, 1))))
        x, y = np.unravel_index(np.argmax(error[:, :, z]), error[:, :, z].shape) if error.any() else (gt.shape[0] // 2, gt.shape[1] // 2)
        views = (
            (hu[:, :, z].T, gt[:, :, z].T, pred[:, :, z].T),
            (hu[:, y, :].T, gt[:, y, :].T, pred[:, y, :].T),
        )
        for row, (img, g, p) in enumerate(views):
            ax = axes[row, col]
            aspect = 1.0 if row == 0 else float(zooms[2] / zooms[0])
            ax.imshow(np.clip(img, -125, 275), cmap="gray", origin="lower", aspect=aspect)
            if g.any():
                ax.contour(g, levels=[0.5], colors="#2ca02c", linewidths=1)
            if p.any():
                ax.contour(p, levels=[0.5], colors="#d62728", linewidths=1)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0, col].set_xlabel(f"{pid}  dice {float(metrics[(reference, pid)]['dice']):.3f}")
    fig.tight_layout()
    fig.savefig(figures / "worst_cases.png", dpi=160)
    plt.close(fig)
    print(f"figures and tables written to {args.results}")


if __name__ == "__main__":
    main()

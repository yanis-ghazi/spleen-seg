import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from spleenseg.config import PreprocConfig
from spleenseg.metrics import describe, dice, hd95, paired_comparison
from spleenseg.pipeline import mask_image, probability_map, volume_ml, zooms_from_affine
from spleenseg.postprocess import largest_component, to_mask
from spleenseg.splits import image_path, label_path, load_split
from spleentrain.models import model_from_checkpoint
from spleentrain.predict import volume_predictor

VARIANTS = {"raw": False, "lcc": True}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(path, device, overlap):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = model_from_checkpoint(checkpoint)
    return checkpoint, volume_predictor(checkpoint["model"], model, device, overlap=overlap)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/Task09_Spleen"))
    parser.add_argument("--split-file", type=Path, default=Path("splits.json"))
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--ckpt-2d", type=Path)
    parser.add_argument("--ckpt-3d", type=Path)
    parser.add_argument("--external", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out = args.out / args.split
    lock = out / "evaluation_lock.json"
    if args.split == "test" and lock.exists() and not args.force:
        raise SystemExit(f"{lock} exists: the test set was already evaluated")
    out.mkdir(parents=True, exist_ok=True)

    split = load_split(args.split_file)
    patients = split[args.split]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predictors, preprocs, checkpoints = {}, [], {}
    for name, ckpt in (("unet2d", args.ckpt_2d), ("unet3d", args.ckpt_3d)):
        if ckpt is None:
            continue
        checkpoint, predictor = load_model(ckpt, device, args.overlap)
        predictors[name] = predictor
        preprocs.append(PreprocConfig.from_dict(checkpoint["preproc"]))
        checkpoints[name] = {"path": str(ckpt), "sha256": sha256(ckpt)}
    if len({p for p in preprocs}) > 1:
        raise SystemExit("checkpoints were trained with different preprocessing configs")
    preproc = preprocs[0] if preprocs else PreprocConfig()

    external = {}
    for item in args.external:
        name, directory = item.split("=", 1)
        external[name] = Path(directory)
    if not predictors and not external:
        raise SystemExit("nothing to evaluate")

    rows = []
    for pid in patients:
        image = nib.load(str(image_path(args.root, pid)))
        gt_img = nib.load(str(label_path(args.root, pid)))
        gt = gt_img.get_fdata(dtype=np.float32) > 0.5
        spacing = zooms_from_affine(image.affine)
        gt_ml = volume_ml(gt, image.affine)

        masks = {}
        for name, predictor in predictors.items():
            probability = probability_map(image, predictor, preproc)
            for variant, keep in VARIANTS.items():
                masks[(name, variant)] = to_mask(probability, keep)
        for name, directory in external.items():
            raw = nib.load(str(directory / f"{pid}.nii.gz")).get_fdata(dtype=np.float32) > 0.5
            masks[(name, "raw")] = raw.astype(np.uint8)
            masks[(name, "lcc")] = largest_component(raw) if raw.any() else raw.astype(np.uint8)

        for (name, variant), mask in masks.items():
            target = out / "predictions" / name / variant
            target.mkdir(parents=True, exist_ok=True)
            nib.save(mask_image(mask, image), str(target / f"{pid}.nii.gz"))
            pred_ml = volume_ml(mask, image.affine)
            rows.append(
                {
                    "patient": pid,
                    "model": name,
                    "variant": variant,
                    "dice": dice(mask, gt),
                    "hd95_mm": hd95(mask, gt, spacing),
                    "gt_volume_ml": gt_ml,
                    "pred_volume_ml": pred_ml,
                }
            )
        print(f"evaluated {pid}", flush=True)

    with open(out / "per_patient.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def column(model, variant, key):
        selected = {r["patient"]: r[key] for r in rows if r["model"] == model and r["variant"] == variant}
        return np.array([selected[p] for p in patients], dtype=float)

    names = sorted({r["model"] for r in rows})
    summary = {
        "split": args.split,
        "patients": patients,
        "seed_split": split["seed"],
        "n_boot": args.n_boot,
        "bootstrap_seed": args.seed,
        "hd95_convention": "max of the two directed 95th percentiles of surface distances, in mm",
        "checkpoints": checkpoints,
        "models": {},
        "paired_3d_vs_2d": {},
    }
    for name in names:
        summary["models"][name] = {
            variant: {
                key: describe(column(name, variant, key), args.n_boot, args.seed)
                for key in ("dice", "hd95_mm")
            }
            for variant in VARIANTS
        }
    if "unet2d" in names and "unet3d" in names:
        for variant in VARIANTS:
            summary["paired_3d_vs_2d"][variant] = {
                key: paired_comparison(
                    column("unet2d", variant, key),
                    column("unet3d", variant, key),
                    args.n_boot,
                    seed=args.seed,
                )
                for key in ("dice", "hd95_mm")
            }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    for name in names:
        for variant in VARIANTS:
            d = summary["models"][name][variant]["dice"]
            h = summary["models"][name][variant]["hd95_mm"]
            print(
                f"{name:8s} {variant:3s} dice {d['mean']:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}] "
                f"hd95 {h['mean']:.2f} mm [{h['ci_low']:.2f}, {h['ci_high']:.2f}]"
            )

    if args.split == "test":
        lock.write_text(
            json.dumps(
                {"evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "checkpoints": checkpoints, "patients": patients},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

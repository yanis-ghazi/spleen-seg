import argparse
import json
import re
from pathlib import Path

START, END = "<!-- results:start -->", "<!-- results:end -->"
LABELS = {"unet2d": "2D U-Net (stacked)", "unet3d": "3D U-Net (patches)"}
VARIANTS = {"raw": "none", "lcc": "largest component"}


def interval(stat, digits):
    return f"{stat['mean']:.{digits}f} [{stat['ci_low']:.{digits}f}, {stat['ci_high']:.{digits}f}]"


def build_block(results):
    summary = json.loads((results / "test" / "summary.json").read_text())
    n = len(summary["patients"])
    lines = [
        f"Held-out test set: {n} patients, evaluated once in the native CT grid. "
        f"Mean with 95% bootstrap CI over patients ({summary['n_boot']} resamples).",
        "",
        "| Model | Post-processing | Dice | HD95 (mm) |",
        "|---|---|---|---|",
    ]
    for name, variants in summary["models"].items():
        for variant, label in VARIANTS.items():
            stats = variants[variant]
            lines.append(
                f"| {LABELS.get(name, name)} | {label} | {interval(stats['dice'], 3)} | {interval(stats['hd95_mm'], 2)} |"
            )
    paired = summary.get("paired_3d_vs_2d", {})
    if paired:
        lines += ["", "Paired difference, 3D minus 2D, on the same test patients:", "", "| Post-processing | Metric | Mean difference | Wilcoxon p |", "|---|---|---|---|"]
        for variant, label in VARIANTS.items():
            for key, name, digits in (("dice", "Dice", 3), ("hd95_mm", "HD95 (mm)", 2)):
                row = paired[variant][key]
                lines.append(f"| {label} | {name} | {interval({'mean': row['mean_diff'], 'ci_low': row['ci_low'], 'ci_high': row['ci_high']}, digits)} | {row['wilcoxon_p']:.3f} |")
    parity = results / "onnx_parity.json"
    if parity.exists():
        report = json.loads(parity.read_text())
        lines += ["", f"ONNX export: max absolute logit difference vs PyTorch on a random patch {report['max_abs_logit_diff_random_patch']:.2e}."]
        for volume in report["volumes"]:
            lines.append(
                f"On {volume['patient']}, max probability difference {volume['max_abs_prob_diff']:.2e}, "
                f"{volume['mask_disagreement_voxels']} of {volume['mask_voxels']} mask voxels differ."
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    text = args.readme.read_text()
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
    block = f"{START}\n{build_block(args.results)}\n{END}"
    args.readme.write_text(pattern.sub(lambda _: block, text))


if __name__ == "__main__":
    main()

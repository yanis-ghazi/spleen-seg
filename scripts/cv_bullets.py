import argparse
import json
from pathlib import Path


def fmt(stat, digits=3):
    return f"{stat['mean']:.{digits}f} (IC95 % {stat['ci_low']:.{digits}f}–{stat['ci_high']:.{digits}f})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--split-file", type=Path, default=Path("splits.json"))
    parser.add_argument("--n-tests", type=int)
    parser.add_argument("--n-patients", type=int, default=41)
    args = parser.parse_args()

    summary = json.loads((args.results / "test" / "summary.json").read_text())
    split = json.loads(args.split_file.read_text())
    sizes = f"{len(split['train'])}/{len(split['val'])}/{len(split['test'])}"
    n_test = len(summary["patients"])
    m3 = summary["models"]["unet3d"]["lcc"]
    m2 = summary["models"]["unet2d"]["lcc"]
    paired = summary["paired_3d_vs_2d"]["lcc"]
    parity = args.results / "onnx_parity.json"

    first = (
        f"Segmentation 3D de la rate sur scanner (MSD Task09, {args.n_patients} volumes, split par patient {sizes}) : "
        f"U-Net 3D MONAI entraîné par patchs 96³ avec sliding window, prétraitement partagé entre entraînement et inférence ; "
        f"Dice {fmt(m3['dice'])} et HD95 {m3['hd95_mm']['mean']:.1f} mm sur {n_test} patients de test jamais utilisés avant l'évaluation finale ;"
    )
    second = (
        f"Comparaison appariée 2D vs 3D sur les mêmes patients (baseline U-Net 2D empilée : Dice {m2['dice']['mean']:.3f} ; "
        f"écart moyen {paired['dice']['mean_diff']:+.3f}, bootstrap sur patients) ; analyse d'erreurs par patient et par coupe (pôles, contraste, volume) ;"
    )
    third = "Export ONNX"
    if parity.exists():
        third += f" (écart max sur les logits {json.loads(parity.read_text())['max_abs_logit_diff_random_patch']:.1e})"
    third += " ; API FastAPI (NIfTI ou DICOM vers masque et volume en mL), image Docker sans PyTorch"
    if args.n_tests:
        third += f" ; {args.n_tests} tests pytest sur volumes synthétiques"
    third += "."

    for bullet in (first, second, third):
        print(f"- {bullet}")


if __name__ == "__main__":
    main()

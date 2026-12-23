import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import pytest

pytest.importorskip("torch")
pytest.importorskip("monai")
pytest.importorskip("matplotlib")

from synthetic import synthetic_case

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(script, *args):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, f"{script}\n{result.stdout}\n{result.stderr}"
    return result.stdout


@pytest.mark.slow
def test_full_pipeline_on_synthetic_msd(tmp_path):
    root = tmp_path / "data" / "Task09_Spleen"
    (root / "imagesTr").mkdir(parents=True)
    (root / "labelsTr").mkdir()
    for i in range(14):
        image, label = synthetic_case(
            shape=(40, 40, 24),
            spacing=(2.0, 2.0, 3.0),
            spleen_shift=((i % 3) * 2.0, 0.0, (i % 2) * 3.0),
            permuted=i % 2 == 1,
            seed=i,
        )
        nib.save(image, str(root / "imagesTr" / f"spleen_{i}.nii.gz"))
        nib.save(label, str(root / "labelsTr" / f"spleen_{i}.nii.gz"))

    splits, cache, runs, results, models = (tmp_path / n for n in ("splits.json", "cache", "runs", "results", "models"))
    run("prepare_data.py", "--data-dir", tmp_path / "data", "--split-file", splits, "--cache-dir", cache, "--spacing", 2.0, "--n-val", 3, "--n-test", 3)
    split = json.loads(splits.read_text())
    assert not list(cache.glob(f"{split['test'][0]}.npz"))

    common = ["--split-file", splits, "--cache-dir", cache, "--num-workers", 0, "--val-every", 10, "--max-iters", 20]
    run("train.py", "--mode", "2d", *common, "--channels", "4,8,16", "--roi", "32,32", "--batch-size", 4, "--out-dir", runs / "2d")
    run("train.py", "--mode", "3d", *common, "--channels", "4,8,16", "--roi", "16,16,16", "--batch-size", 2, "--out-dir", runs / "3d")
    assert (runs / "3d" / "best.pt").exists() and (runs / "3d" / "history.json").exists()

    run("train.py", "--mode", "3d", *common, "--channels", "4,8,16", "--roi", "16,16,16", "--batch-size", 2, "--out-dir", runs / "3d", "--resume", "--max-iters", 30)

    evaluation = ["--root", root, "--split-file", splits, "--ckpt-2d", runs / "2d" / "best.pt", "--ckpt-3d", runs / "3d" / "best.pt", "--out", results, "--n-boot", 200, "--overlap", 0.25]
    run("evaluate.py", "--split", "val", *evaluation)
    run("evaluate.py", "--split", "test", *evaluation)
    summary = json.loads((results / "test" / "summary.json").read_text())
    assert set(summary["models"]) == {"unet2d", "unet3d"}
    assert summary["paired_3d_vs_2d"]["lcc"]["dice"]["n"] == 3
    assert (results / "test" / "evaluation_lock.json").exists()

    rerun = subprocess.run([sys.executable, str(SCRIPTS / "evaluate.py"), "--split", "test", *map(str, evaluation)], capture_output=True, text=True, cwd=ROOT)
    assert rerun.returncode != 0 and "already evaluated" in (rerun.stderr + rerun.stdout)

    run("export_onnx.py", "--ckpt", runs / "3d" / "best.pt", "--out-dir", models, "--cache-dir", cache, "--split-file", splits, "--report", results / "onnx_parity.json", "--overlap", 0.25)
    parity = json.loads((results / "onnx_parity.json").read_text())
    assert parity["max_abs_logit_diff_random_patch"] < 1e-3
    for volume in parity["volumes"]:
        assert volume["max_abs_prob_diff"] < 1e-3

    from spleenseg.inference import SpleenSegmenter

    served = SpleenSegmenter.from_dir(models).segment(nib.load(str(root / "imagesTr" / f"{split['test'][0]}.nii.gz")))
    assert served.mask.shape == nib.load(str(root / "imagesTr" / f"{split['test'][0]}.nii.gz")).shape

    run("error_analysis.py", "--root", root, "--results", results / "test")
    for name in ("dice_per_patient", "dice_vs_features", "error_by_position", "worst_cases"):
        assert (results / "test" / "figures" / f"{name}.png").stat().st_size > 0
    for name in ("patient_features", "slice_errors", "correlations", "pole_summary"):
        assert (results / "test" / f"{name}.csv").stat().st_size > 0

    readme = tmp_path / "README.md"
    readme.write_text("before\n<!-- results:start -->\nold\n<!-- results:end -->\nafter\n")
    run("render_readme.py", "--readme", readme, "--results", results)
    text = readme.read_text()
    assert "old" not in text and "3D U-Net" in text and text.startswith("before") and text.rstrip().endswith("after")

    bullets = run("cv_bullets.py", "--results", results, "--split-file", splits, "--n-tests", 7)
    assert bullets.count("\n- ") == 2 and bullets.startswith("- ")
    assert "7 tests pytest" in bullets

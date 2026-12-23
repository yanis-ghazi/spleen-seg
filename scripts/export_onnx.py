import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from spleenseg.cache import load_cached
from spleenseg.config import PreprocConfig, RuntimeConfig, write_meta
from spleenseg.inference import META_FILE, MODEL_FILE
from spleenseg.sliding import predict_volume_3d
from spleentrain.models import model_from_checkpoint
from spleentrain.predict import torch_predict_fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--no-lcc", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--split-file", type=Path, default=Path("splits.json"))
    parser.add_argument("--parity-volumes", type=int, default=2)
    parser.add_argument("--report", type=Path, default=Path("results/onnx_parity.json"))
    args = parser.parse_args()

    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    spec = checkpoint["model"]
    if spec["dim"] != 3:
        raise SystemExit("only the 3D model is exported")
    model = model_from_checkpoint(checkpoint)
    roi = tuple(spec["roi"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / MODEL_FILE
    dummy = torch.zeros(1, 1, *roi)
    kwargs = dict(
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **kwargs)

    preproc = PreprocConfig.from_dict(checkpoint["preproc"])
    runtime = RuntimeConfig(
        roi=roi,
        overlap=args.overlap,
        batch_size=args.batch_size,
        keep_largest_component=not args.no_lcc,
    )
    write_meta(args.out_dir / META_FILE, preproc, runtime, model=spec, source_checkpoint=args.ckpt.name)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    torch_fn = torch_predict_fn(model, torch.device("cpu"), amp=False)
    onnx_fn = lambda batch: session.run(None, {"image": batch})[0]

    rng = np.random.default_rng(0)
    patch = rng.random((2, 1, *roi), dtype=np.float32)
    logit_diff = float(np.abs(torch_fn(patch) - onnx_fn(patch)).max())
    report = {
        "opset": 17,
        "patch_shape": list(roi),
        "max_abs_logit_diff_random_patch": logit_diff,
        "volumes": [],
    }

    if args.split_file.exists() and args.cache_dir.exists():
        patients = json.loads(args.split_file.read_text())["val"][: args.parity_volumes]
        for pid in patients:
            image, _ = load_cached(args.cache_dir, pid)
            p_torch = predict_volume_3d(image, torch_fn, roi, args.overlap, args.batch_size)
            p_onnx = predict_volume_3d(image, onnx_fn, roi, args.overlap, args.batch_size)
            report["volumes"].append(
                {
                    "patient": pid,
                    "max_abs_prob_diff": float(np.abs(p_torch - p_onnx).max()),
                    "mask_disagreement_voxels": int(np.count_nonzero((p_torch >= 0.5) != (p_onnx >= 0.5))),
                    "mask_voxels": int(np.count_nonzero(p_torch >= 0.5)),
                }
            )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

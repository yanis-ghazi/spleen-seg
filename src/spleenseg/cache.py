import json
from dataclasses import asdict
from pathlib import Path

import nibabel as nib
import numpy as np

from .config import PreprocConfig
from .preprocessing import preprocess_pair
from .splits import image_path, label_path

CONFIG_FILE = "preproc.json"


def build_cache(root, patient_ids, out_dir, cfg=PreprocConfig(), overwrite=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_file = out_dir / CONFIG_FILE
    if config_file.exists() and not overwrite:
        if json.loads(config_file.read_text()) != asdict(cfg):
            raise ValueError("cache was built with a different preprocessing config")
    config_file.write_text(json.dumps(asdict(cfg), indent=2))

    paths = []
    for pid in patient_ids:
        target = out_dir / f"{pid}.npz"
        paths.append(target)
        if target.exists() and not overwrite:
            continue
        image, label, _ = preprocess_pair(
            nib.load(str(image_path(root, pid))),
            nib.load(str(label_path(root, pid))),
            cfg,
        )
        np.savez(target, image=image, label=label)
    return paths


def load_cached(cache_dir, patient_id):
    with np.load(Path(cache_dir) / f"{patient_id}.npz") as data:
        return data["image"], data["label"]

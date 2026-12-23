import json
from pathlib import Path

import numpy as np

SPLIT_NAMES = ("train", "val", "test")
SUFFIX = ".nii.gz"


def image_path(root, patient_id):
    return Path(root) / "imagesTr" / f"{patient_id}{SUFFIX}"


def label_path(root, patient_id):
    return Path(root) / "labelsTr" / f"{patient_id}{SUFFIX}"


def list_patients(root):
    images = Path(root) / "imagesTr"
    ids = sorted(
        p.name[: -len(SUFFIX)]
        for p in images.glob(f"*{SUFFIX}")
        if not p.name.startswith("._")
    )
    if not ids:
        raise FileNotFoundError(f"no {SUFFIX} volumes found in {images}")
    return ids


def assert_no_leakage(split):
    seen = {}
    for name in SPLIT_NAMES:
        ids = split[name]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate patient in {name}")
        for pid in ids:
            if pid in seen:
                raise ValueError(f"patient {pid} appears in {seen[pid]} and {name}")
            seen[pid] = name


def make_split(ids, seed, n_val=6, n_test=6):
    ids = sorted(ids)
    if n_val + n_test >= len(ids):
        raise ValueError("not enough patients for the requested split")
    order = np.random.default_rng(seed).permutation(len(ids))
    shuffled = [ids[i] for i in order]
    split = {
        "seed": seed,
        "test": sorted(shuffled[:n_test]),
        "val": sorted(shuffled[n_test : n_test + n_val]),
        "train": sorted(shuffled[n_test + n_val :]),
    }
    assert_no_leakage(split)
    return split


def save_split(split, path):
    assert_no_leakage(split)
    Path(path).write_text(json.dumps(split, indent=2))


def load_split(path):
    split = json.loads(Path(path).read_text())
    assert_no_leakage(split)
    return split

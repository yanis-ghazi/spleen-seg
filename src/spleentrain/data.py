import numpy as np
import torch
from monai import transforms as T
from monai.data import DataLoader
from torch.utils.data import Dataset

from spleenseg.cache import load_cached

KEYS = ["image", "label"]


def _augmentations(dim):
    rotation = (0.26,) * (1 if dim == 2 else 3)
    scale = (0.1,) * dim
    return [
        T.RandAffined(
            keys=KEYS,
            prob=0.3,
            rotate_range=rotation,
            scale_range=scale,
            mode=("bilinear", "nearest"),
            padding_mode="border",
        ),
        T.RandGaussianNoised(keys="image", prob=0.15, std=0.02),
        T.RandGaussianSmoothd(
            keys="image",
            prob=0.1,
            sigma_x=(0.5, 1.0),
            sigma_y=(0.5, 1.0),
            sigma_z=(0.5, 1.0) if dim == 3 else (0.5, 1.0),
        ),
        T.RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
        T.RandShiftIntensityd(keys="image", offsets=0.05, prob=0.3),
        T.RandAdjustContrastd(keys="image", gamma=(0.8, 1.25), prob=0.2),
    ]


def train_transform(dim, roi):
    return T.Compose(
        [
            T.EnsureTyped(keys=KEYS, track_meta=False),
            T.SpatialPadd(keys=KEYS, spatial_size=roi),
            T.RandCropByPosNegLabeld(
                keys=KEYS,
                label_key="label",
                spatial_size=roi,
                pos=1,
                neg=1,
                num_samples=1,
                image_key="image" if dim == 3 else None,
                image_threshold=0,
            ),
            *_augmentations(dim),
        ]
    )


class VolumePatches(Dataset):
    def __init__(self, cache_dir, patient_ids, roi, repeats=40):
        self.volumes = [load_cached(cache_dir, pid) for pid in patient_ids]
        self.transform = train_transform(3, roi)
        self.repeats = repeats

    def __len__(self):
        return len(self.volumes) * self.repeats

    def __getitem__(self, index):
        image, label = self.volumes[index % len(self.volumes)]
        return self.transform({"image": image[None], "label": label[None]})


class SlicePatches(Dataset):
    def __init__(self, cache_dir, patient_ids, roi, negative_ratio=0.5, seed=0, repeats=1):
        self.volumes = [load_cached(cache_dir, pid) for pid in patient_ids]
        rng = np.random.default_rng(seed)
        positives, negatives = [], []
        for v, (_, label) in enumerate(self.volumes):
            has_spleen = label.reshape(-1, label.shape[2]).any(axis=0)
            positives += [(v, z) for z in np.nonzero(has_spleen)[0]]
            negatives += [(v, z) for z in np.nonzero(~has_spleen)[0]]
        keep = min(len(negatives), int(round(len(positives) * negative_ratio)))
        chosen = rng.choice(len(negatives), size=keep, replace=False) if keep else []
        self.index = positives + [negatives[i] for i in chosen]
        self.transform = train_transform(2, roi)
        self.repeats = repeats

    def __len__(self):
        return len(self.index) * self.repeats

    def __getitem__(self, i):
        v, z = self.index[i % len(self.index)]
        image, label = self.volumes[v]
        return self.transform({"image": image[None, :, :, z], "label": label[None, :, :, z]})


def make_loader(dataset, batch_size, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output

from .config import PreprocConfig


@dataclass(frozen=True)
class Geometry:
    shape: tuple
    affine: np.ndarray
    original_shape: tuple
    original_affine: np.ndarray


def _float_image(img):
    data = img.get_fdata(dtype=np.float32)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {data.shape}")
    return nib.Nifti1Image(data, img.affine)


def apply_window(hu, cfg):
    clipped = np.clip(hu, cfg.hu_min, cfg.hu_max)
    return ((clipped - cfg.hu_min) / (cfg.hu_max - cfg.hu_min)).astype(np.float32)


def preprocess_image(img, cfg=PreprocConfig()):
    source = _float_image(img)
    canonical = nib.as_closest_canonical(source)
    resampled = resample_to_output(
        canonical,
        voxel_sizes=cfg.spacing_mm,
        order=1,
        mode="constant",
        cval=cfg.pad_hu,
    )
    volume = apply_window(resampled.get_fdata(dtype=np.float32), cfg)
    geometry = Geometry(
        shape=tuple(resampled.shape),
        affine=np.array(resampled.affine),
        original_shape=tuple(source.shape),
        original_affine=np.array(source.affine),
    )
    return volume, geometry


def preprocess_label(label_img, geometry):
    data = label_img.get_fdata(dtype=np.float32)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    source = nib.Nifti1Image((data > 0.5).astype(np.float32), label_img.affine)
    resampled = resample_from_to(
        source, (geometry.shape, geometry.affine), order=0, mode="constant", cval=0
    )
    return (resampled.get_fdata(dtype=np.float32) > 0.5).astype(np.uint8)


def preprocess_pair(img, label_img, cfg=PreprocConfig()):
    volume, geometry = preprocess_image(img, cfg)
    return volume, preprocess_label(label_img, geometry), geometry


def restore_to_original(volume, geometry, order=1):
    source = nib.Nifti1Image(
        np.ascontiguousarray(volume, dtype=np.float32), geometry.affine
    )
    restored = resample_from_to(
        source,
        (geometry.original_shape, geometry.original_affine),
        order=order,
        mode="constant",
        cval=0,
    )
    return restored.get_fdata(dtype=np.float32)

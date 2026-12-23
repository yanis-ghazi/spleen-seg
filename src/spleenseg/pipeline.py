import nibabel as nib
import numpy as np

from .config import PreprocConfig
from .preprocessing import preprocess_image, restore_to_original


def probability_map(img, predict_volume, preproc=PreprocConfig()):
    volume, geometry = preprocess_image(img, preproc)
    return restore_to_original(predict_volume(volume), geometry, order=1)


def zooms_from_affine(affine):
    return np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0))


def volume_ml(mask, affine):
    voxel_mm3 = float(np.prod(zooms_from_affine(affine)))
    return float(np.count_nonzero(mask)) * voxel_mm3 / 1000.0


def mask_image(mask, reference):
    out = nib.Nifti1Image(mask.astype(np.uint8), reference.affine)
    out.set_data_dtype(np.uint8)
    return out

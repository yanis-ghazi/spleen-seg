import nibabel as nib
import numpy as np
import pytest

from spleenseg.cache import build_cache, load_cached
from spleenseg.config import PreprocConfig
from spleenseg.metrics import dice
from spleenseg.preprocessing import (
    apply_window,
    preprocess_image,
    preprocess_label,
    restore_to_original,
)
from synthetic import synthetic_case


@pytest.mark.parametrize("permuted", [False, True])
def test_output_is_isotropic_and_windowed(preproc, permuted):
    image, _ = synthetic_case(permuted=permuted)
    volume, geometry = preprocess_image(image, preproc)
    zooms = np.sqrt((geometry.affine[:3, :3] ** 2).sum(axis=0))
    assert np.allclose(zooms, preproc.spacing_mm)
    assert volume.shape == geometry.shape
    assert volume.dtype == np.float32
    assert volume.min() >= 0.0 and volume.max() <= 1.0
    assert nib.aff2axcodes(geometry.affine) == ("R", "A", "S")


def test_window_maps_bounds():
    cfg = PreprocConfig(hu_min=-100.0, hu_max=300.0)
    out = apply_window(np.array([-500.0, -100.0, 100.0, 300.0, 900.0]), cfg)
    assert np.allclose(out, [0.0, 0.0, 0.5, 1.0, 1.0])


@pytest.mark.parametrize("permuted", [False, True])
def test_label_roundtrip_through_iso_grid(preproc, permuted):
    image, label = synthetic_case(permuted=permuted)
    _, geometry = preprocess_image(image, preproc)
    iso_label = preprocess_label(label, geometry)
    restored = restore_to_original(iso_label.astype(np.float32), geometry, order=1) >= 0.5
    assert restored.shape == label.shape
    assert dice(restored, label.get_fdata() > 0.5) > 0.9


def test_orientation_does_not_change_iso_volume(preproc):
    standard, _ = synthetic_case(permuted=False)
    permuted, _ = synthetic_case(permuted=True)
    a, _ = preprocess_image(standard, preproc)
    b, _ = preprocess_image(permuted, preproc)
    assert a.shape[2] == b.shape[2]
    assert sorted(a.shape) == sorted(b.shape)


def test_cache_matches_inference_preprocessing(tmp_path, preproc):
    root = tmp_path / "Task09_Spleen"
    (root / "imagesTr").mkdir(parents=True)
    (root / "labelsTr").mkdir()
    image, label = synthetic_case()
    nib.save(image, str(root / "imagesTr" / "spleen_1.nii.gz"))
    nib.save(label, str(root / "labelsTr" / "spleen_1.nii.gz"))

    build_cache(root, ["spleen_1"], tmp_path / "cache", preproc)
    cached_image, cached_label = load_cached(tmp_path / "cache", "spleen_1")
    reloaded = nib.load(str(root / "imagesTr" / "spleen_1.nii.gz"))
    direct, _ = preprocess_image(reloaded, preproc)

    assert np.array_equal(cached_image, direct)
    assert cached_label.shape == direct.shape
    assert cached_label.sum() > 0


def test_cache_refuses_mismatched_config(tmp_path, preproc):
    root = tmp_path / "Task09_Spleen"
    (root / "imagesTr").mkdir(parents=True)
    (root / "labelsTr").mkdir()
    image, label = synthetic_case()
    nib.save(image, str(root / "imagesTr" / "spleen_1.nii.gz"))
    nib.save(label, str(root / "labelsTr" / "spleen_1.nii.gz"))
    build_cache(root, ["spleen_1"], tmp_path / "cache", preproc)
    with pytest.raises(ValueError):
        build_cache(root, ["spleen_1"], tmp_path / "cache", PreprocConfig(spacing_mm=2.0))

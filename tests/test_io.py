import random

import numpy as np
import pytest

from dicom_helpers import write_series
from spleenseg.io import load_dicom_series, load_uploaded


@pytest.fixture
def hu_volume():
    rng = np.random.default_rng(0)
    return rng.integers(-500, 400, size=(24, 20, 8)).astype(np.float32)


def test_series_is_sorted_and_converted_to_hu(tmp_path, hu_volume):
    paths = write_series(tmp_path, hu_volume)
    random.Random(0).shuffle(paths)
    img = load_dicom_series(paths)
    assert img.shape == hu_volume.shape
    assert np.array_equal(img.get_fdata(), hu_volume)


def test_affine_encodes_spacing_and_lps_to_ras(tmp_path, hu_volume):
    img = load_dicom_series(write_series(tmp_path, hu_volume, pixel_spacing=(0.8, 0.9), slice_spacing=3.0))
    zooms = np.sqrt((img.affine[:3, :3] ** 2).sum(axis=0))
    assert zooms == pytest.approx([0.9, 0.8, 3.0])
    assert img.affine[0, 0] == pytest.approx(-0.9)
    assert img.affine[1, 1] == pytest.approx(-0.8)
    assert img.affine[2, 2] == pytest.approx(3.0)
    assert img.affine[:3, 3] == pytest.approx([100.0, 120.0, 50.0])


def test_largest_series_is_selected(tmp_path, hu_volume):
    main = tmp_path / "main"
    other = tmp_path / "other"
    main.mkdir()
    other.mkdir()
    paths = write_series(main, hu_volume)
    paths += write_series(other, hu_volume[:, :, :3], origin=(0.0, 0.0, 0.0))
    assert load_dicom_series(paths).shape == hu_volume.shape


def test_non_uniform_spacing_is_rejected(tmp_path, hu_volume):
    paths = write_series(tmp_path, hu_volume)
    paths.pop(3)
    with pytest.raises(ValueError):
        load_dicom_series(paths)


def test_garbage_is_rejected(tmp_path):
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"not a dicom file")
    with pytest.raises(ValueError):
        load_dicom_series([junk])


def test_uploaded_multiple_dicom_files(tmp_path, hu_volume):
    paths = write_series(tmp_path, hu_volume)
    files = [(p.name, p.read_bytes()) for p in paths]
    assert load_uploaded(files).shape == hu_volume.shape

import numpy as np
import pytest

from spleenseg.inference import SpleenSegmenter
from spleenseg.metrics import dice
from synthetic import synthetic_case


@pytest.mark.parametrize("permuted", [False, True])
def test_end_to_end_recovers_synthetic_spleen(model_dir, permuted):
    image, label = synthetic_case(permuted=permuted)
    result = SpleenSegmenter.from_dir(model_dir).segment(image)
    truth = label.get_fdata() > 0.5
    mask = result.mask.get_fdata() > 0.5

    assert result.mask.shape == image.shape
    assert np.allclose(result.mask.affine, image.affine)
    assert dice(mask, truth) > 0.9


def test_volume_is_reported_in_millilitres(model_dir):
    image, label = synthetic_case(spacing=(1.5, 1.5, 3.0))
    result = SpleenSegmenter.from_dir(model_dir).segment(image)
    truth_ml = float(np.count_nonzero(label.get_fdata())) * 1.5 * 1.5 * 3.0 / 1000.0
    assert result.volume_ml == pytest.approx(truth_ml, rel=0.1)
    assert result.voxel_count == int(np.count_nonzero(result.mask.get_fdata()))
    assert result.spacing_mm == pytest.approx((1.5, 1.5, 3.0))


def test_largest_component_removes_isolated_blob(model_dir):
    image, _ = synthetic_case()
    data = image.get_fdata().copy()
    data[2:5, 2:5, 2:5] = 200.0
    from nibabel import Nifti1Image

    result = SpleenSegmenter.from_dir(model_dir).segment(Nifti1Image(data, image.affine))
    mask = result.mask.get_fdata() > 0.5
    assert not mask[2:5, 2:5, 2:5].any()


def test_empty_volume_gives_zero_volume(model_dir):
    from nibabel import Nifti1Image

    data = np.full((40, 40, 20), -1000.0, dtype=np.float32)
    result = SpleenSegmenter.from_dir(model_dir).segment(Nifti1Image(data, np.diag([2.0, 2.0, 3.0, 1.0])))
    assert result.voxel_count == 0 and result.volume_ml == 0.0

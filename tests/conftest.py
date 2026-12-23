import pytest

from spleenseg.config import PreprocConfig, RuntimeConfig, write_meta
from spleenseg.inference import META_FILE, MODEL_FILE
from synthetic import synthetic_case, threshold_onnx_model


@pytest.fixture
def preproc():
    return PreprocConfig(spacing_mm=1.5)


@pytest.fixture
def model_dir(tmp_path, preproc):
    directory = tmp_path / "models"
    directory.mkdir()
    threshold_onnx_model(directory / MODEL_FILE)
    write_meta(
        directory / META_FILE,
        preproc,
        RuntimeConfig(roi=(32, 32, 32), overlap=0.5, batch_size=2, keep_largest_component=True),
    )
    return directory


@pytest.fixture
def case():
    return synthetic_case()

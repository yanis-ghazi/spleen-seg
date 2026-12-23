import base64
import gzip
import io
import zipfile

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dicom_helpers import write_series
from spleenseg.api import create_app
from spleenseg.metrics import dice
from synthetic import synthetic_case


@pytest.fixture
def client(model_dir):
    return TestClient(create_app(model_dir))


def nifti_payload(image):
    return gzip.compress(image.to_bytes())


def decode_mask(encoded):
    raw = gzip.decompress(base64.b64decode(encoded))
    return nib.Nifti1Image.from_bytes(raw)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_health_without_model_reports_unavailable(tmp_path):
    response = TestClient(create_app(tmp_path / "missing")).get("/health")
    assert response.status_code == 503


def test_segment_nifti_upload(client):
    image, label = synthetic_case()
    response = client.post("/segment", files=[("files", ("scan.nii.gz", nifti_payload(image), "application/gzip"))])
    assert response.status_code == 200
    body = response.json()
    mask = decode_mask(body["mask_nifti_gz_base64"])
    assert mask.shape == image.shape
    assert dice(mask.get_fdata() > 0.5, label.get_fdata() > 0.5) > 0.9
    expected_ml = float(np.count_nonzero(label.get_fdata())) * 1.5 * 1.5 * 3.0 / 1000.0
    assert body["volume_ml"] == pytest.approx(expected_ml, rel=0.1)
    assert body["spleen_detected"] is True


def test_segment_nifti_download_has_volume_header(client):
    image, _ = synthetic_case()
    response = client.post("/segment/nifti", files=[("files", ("scan.nii.gz", nifti_payload(image), "application/gzip"))])
    assert response.status_code == 200
    assert float(response.headers["X-Spleen-Volume-mL"]) > 0
    assert nib.Nifti1Image.from_bytes(gzip.decompress(response.content)).shape == image.shape


def test_segment_dicom_zip_matches_nifti(client, tmp_path):
    image, _ = synthetic_case()
    volume = image.get_fdata().astype(np.float32)
    paths = write_series(tmp_path, volume, pixel_spacing=(1.5, 1.5), slice_spacing=3.0)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in paths:
            archive.write(path, path.name)
    response = client.post("/segment", files=[("files", ("series.zip", buffer.getvalue(), "application/zip"))])
    assert response.status_code == 200
    body = response.json()
    assert body["spleen_detected"]
    assert body["spacing_mm"] == pytest.approx([1.5, 1.5, 3.0])
    reference = client.post("/segment", files=[("files", ("scan.nii.gz", nifti_payload(image), "application/gzip"))]).json()
    assert body["volume_ml"] == pytest.approx(reference["volume_ml"], rel=0.1)


def test_segment_dicom_multi_file_upload(client, tmp_path):
    image, _ = synthetic_case()
    paths = write_series(tmp_path, image.get_fdata().astype(np.float32), pixel_spacing=(1.5, 1.5), slice_spacing=3.0)
    files = [("files", (p.name, p.read_bytes(), "application/dicom")) for p in paths]
    assert client.post("/segment", files=files).status_code == 200


def test_invalid_uploads_return_422(client):
    assert client.post("/segment", files=[("files", ("scan.nii.gz", b"garbage", "application/gzip"))]).status_code == 422
    assert client.post("/segment", files=[("files", ("series.zip", b"garbage", "application/zip"))]).status_code == 422
    assert client.post("/segment", files=[("files", ("a.dcm", b"garbage", "application/dicom"))]).status_code == 422
    assert client.post("/segment").status_code == 422

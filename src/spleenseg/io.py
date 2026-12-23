import tempfile
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

MAX_UNZIPPED_BYTES = 4 * 1024**3


def load_nifti(path):
    img = nib.load(str(path))
    return nib.Nifti1Image(img.get_fdata(dtype=np.float32), img.affine)


def save_nifti(img, path):
    nib.save(img, str(path))


def nifti_bytes(img):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mask.nii.gz"
        nib.save(img, str(path))
        return path.read_bytes()


def _read_slices(paths):
    slices = []
    for path in paths:
        try:
            ds = pydicom.dcmread(str(path), force=True)
        except Exception:
            continue
        if all(tag in ds for tag in ("PixelData", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing")):
            slices.append(ds)
    return slices


def load_dicom_series(paths):
    slices = _read_slices(paths)
    if not slices:
        raise ValueError("no readable DICOM image slices found")

    groups = {}
    for ds in slices:
        groups.setdefault(str(getattr(ds, "SeriesInstanceUID", "")), []).append(ds)
    series = max(groups.values(), key=len)
    if len(series) < 2:
        raise ValueError("a DICOM series needs at least two slices")

    orientation = np.array(series[0].ImageOrientationPatient, dtype=float)
    normal = np.cross(orientation[:3], orientation[3:])
    series.sort(key=lambda ds: float(np.dot(np.array(ds.ImagePositionPatient, dtype=float), normal)))

    shapes = {(int(ds.Rows), int(ds.Columns)) for ds in series}
    if len(shapes) != 1:
        raise ValueError("slices of the series have different in-plane sizes")

    positions = np.array([float(np.dot(np.array(ds.ImagePositionPatient, dtype=float), normal)) for ds in series])
    gaps = np.diff(positions)
    spacing = float(np.mean(gaps))
    if spacing <= 0 or np.ptp(gaps) > 0.05 * spacing:
        raise ValueError("slice spacing is not uniform")

    try:
        arrays = [
            ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1))
            + float(getattr(ds, "RescaleIntercept", 0))
            for ds in series
        ]
    except Exception as exc:
        raise ValueError(f"cannot decode pixel data: {exc}") from exc

    row_spacing, col_spacing = (float(v) for v in series[0].PixelSpacing)
    lps = np.eye(4)
    lps[:3, 0] = orientation[:3] * col_spacing
    lps[:3, 1] = orientation[3:] * row_spacing
    lps[:3, 2] = normal * spacing
    lps[:3, 3] = np.array(series[0].ImagePositionPatient, dtype=float)
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps

    volume = np.stack([a.T for a in arrays], axis=-1)
    return nib.Nifti1Image(volume, affine)


def load_uploaded(files):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if len(files) == 1:
            name, payload = files[0]
            lower = name.lower()
            if lower.endswith((".nii", ".nii.gz")):
                path = tmp / ("input.nii.gz" if lower.endswith(".gz") else "input.nii")
                path.write_bytes(payload)
                try:
                    return load_nifti(path)
                except Exception as exc:
                    raise ValueError(f"invalid NIfTI file: {exc}") from exc
            if lower.endswith(".zip"):
                archive = tmp / "series.zip"
                archive.write_bytes(payload)
                try:
                    with zipfile.ZipFile(archive) as zf:
                        if sum(i.file_size for i in zf.infolist()) > MAX_UNZIPPED_BYTES:
                            raise ValueError("archive too large once unzipped")
                        zf.extractall(tmp / "series")
                except zipfile.BadZipFile as exc:
                    raise ValueError("invalid zip archive") from exc
                return load_dicom_series([p for p in (tmp / "series").rglob("*") if p.is_file()])
        paths = []
        for index, (_, payload) in enumerate(files):
            path = tmp / f"slice_{index:05d}.dcm"
            path.write_bytes(payload)
            paths.append(path)
        return load_dicom_series(paths)

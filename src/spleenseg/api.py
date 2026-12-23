import base64
import os
import threading
import time
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from .inference import SpleenSegmenter
from .io import load_uploaded, nifti_bytes


class SegmentationResponse(BaseModel):
    volume_ml: float
    voxel_count: int
    spleen_detected: bool
    spacing_mm: List[float]
    inference_seconds: float
    mask_nifti_gz_base64: str


def create_app(model_dir=None):
    app = FastAPI(title="spleenseg", version="0.1.0")
    state = {"segmenter": None}
    lock = threading.Lock()
    directory = model_dir or os.environ.get("SPLEEN_MODEL_DIR", "/models")

    def segmenter():
        with lock:
            if state["segmenter"] is None:
                try:
                    state["segmenter"] = SpleenSegmenter.from_dir(directory)
                except FileNotFoundError as exc:
                    raise HTTPException(503, f"model not available: {exc}") from exc
            return state["segmenter"]

    def run(files):
        payloads = [(f.filename or "", f.file.read()) for f in files]
        if not payloads or not any(p for _, p in payloads):
            raise HTTPException(422, "no file content received")
        try:
            image = load_uploaded(payloads)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        start = time.perf_counter()
        result = segmenter().segment(image)
        return result, time.perf_counter() - start

    @app.get("/health")
    def health():
        segmenter()
        return {"status": "ok"}

    @app.post("/segment", response_model=SegmentationResponse)
    def segment(files: List[UploadFile] = File(...)):
        result, seconds = run(files)
        return SegmentationResponse(
            volume_ml=result.volume_ml,
            voxel_count=result.voxel_count,
            spleen_detected=result.voxel_count > 0,
            spacing_mm=list(result.spacing_mm),
            inference_seconds=seconds,
            mask_nifti_gz_base64=base64.b64encode(nifti_bytes(result.mask)).decode(),
        )

    @app.post("/segment/nifti")
    def segment_nifti(files: List[UploadFile] = File(...)):
        result, _ = run(files)
        return Response(
            content=nifti_bytes(result.mask),
            media_type="application/gzip",
            headers={
                "X-Spleen-Volume-mL": f"{result.volume_ml:.3f}",
                "Content-Disposition": 'attachment; filename="spleen_mask.nii.gz"',
            },
        )

    return app


app = create_app()

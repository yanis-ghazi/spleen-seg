from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .config import read_meta
from .pipeline import mask_image, probability_map, volume_ml, zooms_from_affine
from .postprocess import to_mask
from .sliding import predict_volume_3d

MODEL_FILE = "spleen_unet3d.onnx"
META_FILE = "model_meta.json"


@dataclass(frozen=True)
class SegmentationResult:
    mask: object
    volume_ml: float
    voxel_count: int
    spacing_mm: tuple


class SpleenSegmenter:
    def __init__(self, model_path, preproc, runtime):
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.preproc = preproc
        self.runtime = runtime

    @classmethod
    def from_dir(cls, directory):
        directory = Path(directory)
        preproc, runtime, _ = read_meta(directory / META_FILE)
        return cls(directory / MODEL_FILE, preproc, runtime)

    def _logits(self, batch):
        return self.session.run(None, {self.input_name: batch})[0]

    def predict_volume(self, volume):
        return predict_volume_3d(
            volume,
            self._logits,
            self.runtime.roi,
            self.runtime.overlap,
            self.runtime.batch_size,
        )

    def segment(self, img):
        probability = probability_map(img, self.predict_volume, self.preproc)
        mask = to_mask(probability, self.runtime.keep_largest_component)
        return SegmentationResult(
            mask=mask_image(mask, img),
            volume_ml=volume_ml(mask, img.affine),
            voxel_count=int(np.count_nonzero(mask)),
            spacing_mm=tuple(float(z) for z in zooms_from_affine(img.affine)),
        )

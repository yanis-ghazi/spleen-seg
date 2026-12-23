import nibabel as nib
import numpy as np
from onnx import TensorProto, helper, numpy_helper

AIR, BODY, SPLEEN = -1000.0, 40.0, 130.0


def ellipsoid(shape, spacing, center_mm, radii_mm):
    grid = np.indices(shape).astype(np.float32)
    total = np.zeros(shape, dtype=np.float32)
    for axis in range(3):
        total += ((grid[axis] * spacing[axis] - center_mm[axis]) / radii_mm[axis]) ** 2
    return total <= 1.0


def synthetic_case(
    shape=(48, 48, 28),
    spacing=(1.5, 1.5, 3.0),
    spleen_shift=(0.0, 0.0, 0.0),
    radii_mm=(10.0, 8.0, 14.0),
    permuted=False,
    seed=0,
):
    extent = [s * sp for s, sp in zip(shape, spacing)]
    center = [e / 2 for e in extent]
    body = ellipsoid(shape, spacing, center, [0.45 * e for e in extent])
    spleen_center = [c + s for c, s in zip(center, spleen_shift)]
    spleen = ellipsoid(shape, spacing, spleen_center, radii_mm)
    rng = np.random.default_rng(seed)
    volume = np.full(shape, AIR, dtype=np.float32)
    volume[body] = BODY
    volume[spleen] = SPLEEN
    volume += rng.normal(0, 4.0, shape).astype(np.float32)

    if permuted:
        affine = np.array(
            [
                [0.0, spacing[1], 0.0, -20.0],
                [-spacing[0], 0.0, 0.0, 30.0],
                [0.0, 0.0, spacing[2], -10.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    else:
        affine = np.diag([-spacing[0], -spacing[1], spacing[2], 1.0])
    return (
        nib.Nifti1Image(volume, affine),
        nib.Nifti1Image(spleen.astype(np.uint8), affine),
    )


def threshold_onnx_model(path, threshold=0.5, gain=20.0):
    weight = np.array([-gain, gain], dtype=np.float32).reshape(2, 1, 1, 1, 1)
    bias = np.array([gain * threshold, -gain * threshold], dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["image", "w", "b"], ["logits"], kernel_shape=[1, 1, 1])],
        "threshold",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 1, None, None, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 2, None, None, None])],
        initializer=[numpy_helper.from_array(weight, "w"), numpy_helper.from_array(bias, "b")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    with open(path, "wb") as handle:
        handle.write(model.SerializeToString())

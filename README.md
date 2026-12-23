# spleenseg

3D spleen segmentation on CT (Medical Segmentation Decathlon, Task09), with a per-patient evaluation protocol, a 2D vs 3D comparison, an error analysis, and a torch-free ONNX inference service.

The focus is the evaluation, not the architecture: patient-level splits, a test set touched once, bootstrap confidence intervals over patients, paired 2D vs 3D comparison, and an analysis of where and why the models fail.

## Data

Task09_Spleen from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/): 41 annotated portal venous CT volumes (the 20 official test volumes have no public labels). Labels: background and spleen. According to the MSD paper the data come from a single institution (Memorial Sloan Kettering Cancer Center).

Split by patient, 29 train / 6 validation / 6 test, drawn with a fixed seed and stored in `splits.json`.

- Validation patients select checkpoints and post-processing. Nothing else is tuned on them.
- Test patients are never cached or loaded during training. `scripts/evaluate.py --split test` writes `results/test/evaluation_lock.json` and refuses to run again unless `--force` is passed, so the test set is evaluated once.
- `tests/test_splits.py` checks that splits are disjoint and reproducible.

## Preprocessing

One implementation (`spleenseg/preprocessing.py`) is used for training caches, evaluation and the API:

1. reorient to RAS,
2. resample to 1.5 mm isotropic (linear for CT, nearest for labels, -1024 HU padding),
3. clip to the soft-tissue window [-125, 275] HU and scale to [0, 1].

Predictions are resampled back to the original grid (linear on probabilities, then threshold at 0.5), so Dice, HD95 and volumes are computed in the native CT space and native spacing. `tests/test_preprocessing.py` checks that the training cache is identical to the inference-time preprocessing.

## Models

- 2D baseline: MONAI U-Net on axial 192x192 crops, whole slices at inference, predictions stacked back into a volume.
- 3D model: MONAI residual U-Net (16-256 channels), trained on 96^3 patches with positive/negative sampling, Dice + cross-entropy loss, AdamW with cosine decay, mixed precision. Inference uses a Gaussian-weighted sliding window (overlap 0.5).
- Augmentations: small rotations and scaling, Gaussian noise and smoothing, intensity scale/shift, gamma. No flips: the spleen is a left-sided organ and flipped scans are anatomically implausible.
- Post-processing: largest connected component, reported next to the raw output.

The sliding window, preprocessing and post-processing are shared between PyTorch evaluation and ONNX serving; only the forward pass differs.

## Evaluation

Per patient, in native space, for each model and each post-processing variant:

- Dice and HD95 (maximum of the two directed 95th percentiles of surface distances, in mm; undefined and counted separately when one mask is empty),
- 95% percentile bootstrap intervals over patients,
- paired 3D minus 2D differences on the same patients, with a bootstrap interval and a Wilcoxon signed-rank test.

With 6 test patients the smallest possible two-sided Wilcoxon p-value is 0.031 and the intervals are wide. Read them as a sanity check on the ranking, not as a precise estimate.

## Results

<!-- results:start -->
Held-out test set: 6 patients, evaluated once in the native CT grid. Mean with 95% bootstrap CI over patients (10000 resamples).

| Model | Post-processing | Dice | HD95 (mm) |
|---|---|---|---|
| 2D U-Net (stacked) | none | 0.945 [0.923, 0.962] | 49.92 [8.41, 114.48] |
| 2D U-Net (stacked) | largest component | 0.952 [0.928, 0.969] | 2.96 [1.49, 5.26] |
| 3D U-Net (patches) | none | 0.944 [0.919, 0.964] | 7.02 [2.00, 15.89] |
| 3D U-Net (patches) | largest component | 0.947 [0.928, 0.964] | 3.46 [2.00, 5.23] |

Paired difference, 3D minus 2D, on the same test patients:

| Post-processing | Metric | Mean difference | Wilcoxon p |
|---|---|---|---|
| none | Dice | -0.000 [-0.007, 0.007] | 0.844 |
| none | HD95 (mm) | -42.90 [-110.98, 1.89] | 0.219 |
| largest component | Dice | -0.005 [-0.015, 0.003] | 0.438 |
| largest component | HD95 (mm) | 0.50 [-0.57, 1.62] | 0.688 |

ONNX export: max absolute logit difference vs PyTorch on a random patch 2.60e-05.
On spleen_17, max probability difference 1.55e-04, 0 of 28815 mask voxels differ.
On spleen_28, max probability difference 1.93e-04, 0 of 47225 mask voxels differ.
<!-- results:end -->

Error analysis (`python scripts/error_analysis.py`) writes to `results/test/`: per-patient features, per-slice errors, Spearman correlations, a pole summary and four figures (`dice_per_patient`, `dice_vs_features`, `error_by_position`, `worst_cases`). What the 6 test patients show, and what they do not:

- Most of the raw HD95 comes from small isolated fragments far from the spleen. With the largest-component step, the 2D HD95 on spleen_16 goes from 207 to 2.5 mm and its predicted volume from 207.1 to 199.9 mL. The 3D model produces fewer of them (raw HD95 7.0 mm against 49.9 mm for 2D).
- Splenic volume error (post-processed prediction against ground truth) averages 3.5% for 2D and 3.6% for 3D. The 2D model over-segments the smallest spleen (spleen_56, +12.7%); the 3D model under-segments the large, low-contrast one (spleen_63, -10.4%, mostly in the superior half).
- Errors are not concentrated at the poles: the outer 15% at each end hold 34% (2D) and 32% (3D) of the error volume, close to the 30% of the length they cover. Slice-wise Dice does collapse at the end slices, but those slices are tiny (down to 0.25 mL), so the volume impact is negligible. The 3D model almost entirely misses the first or last slice of the spleen (slice Dice at most 0.05) in 4 of 6 patients, the 2D model in 1.
- Spearman correlations between Dice and spleen volume, contrast or slice thickness (n = 6, six tests) are not significant after correction; the best, 2D Dice against volume, has rho = 0.83 and p = 0.042 against a Bonferroni threshold of 0.008. spleen_56 (78 mL, 7 mm slices, upper pole surrounded by lung) is the lowest-Dice patient for both models, but that is one patient.
- The volume-error table and the per-slice breakdown were computed after the test errors were known. They are descriptive and were not used to select or tune anything.

## Limitations

- Small test set (6 patients): wide intervals, and a single split can be lucky or unlucky. The 3D model does not beat the 2D baseline here, and 6 patients cannot show that it is worse either; cross-validation over the 41 volumes would be needed to settle it.
- One centre and one contrast phase: no external validation, so nothing is claimed about other scanners, protocols or pathologies.
- Hyperparameters, spacing and HU window were fixed up front and not tuned; the 2D baseline is a simple one.
- The 3D model and the 2D baseline share a preprocessing grid of 1.5 mm; resampling is done without anti-aliasing.
- Largest-component post-processing assumes a single spleen; accessory spleens would be removed.
- The API is a research demo, not a medical device. DICOM input must be an uncompressed (or natively decodable) single series with uniform slice spacing.

## Run

Training and evaluation target a single T4 GPU (Kaggle). `notebooks/kaggle_pipeline.ipynb` runs everything in order.

```bash
pip install -e ".[train,dev]"

python scripts/prepare_data.py --download --data-dir /kaggle/temp/data --cache-dir /kaggle/temp/cache
python scripts/train.py --mode 2d --cache-dir /kaggle/temp/cache
python scripts/train.py --mode 3d --cache-dir /kaggle/temp/cache

python scripts/evaluate.py --split val  --root /kaggle/temp/data/Task09_Spleen --ckpt-2d runs/unet2d/best.pt --ckpt-3d runs/unet3d/best.pt
python scripts/evaluate.py --split test --root /kaggle/temp/data/Task09_Spleen --ckpt-2d runs/unet2d/best.pt --ckpt-3d runs/unet3d/best.pt

python scripts/export_onnx.py --ckpt runs/unet3d/best.pt --cache-dir /kaggle/temp/cache
python scripts/error_analysis.py --root /kaggle/temp/data/Task09_Spleen
python scripts/render_readme.py
```

Training is iteration-based (`--max-iters`, `--val-every`) and resumable (`--resume`) across 12-hour sessions.

### Optional nnU-Net reference

`scripts/prepare_nnunet.py` writes the dataset in nnU-Net v2 format with the same patient split (train and validation patients for training, test patients in `imagesTs`). After training a shortened nnU-Net schedule and predicting the test volumes, `scripts/evaluate.py --split test --external nnunet=<prediction dir>` scores them with exactly the same metrics. This path is a reference point, trained for far fewer epochs than the nnU-Net default, and is not part of the main results.

## Inference service

```bash
docker build -t spleenseg .
docker run -p 8000:8000 spleenseg

curl -F "files=@scan.nii.gz" localhost:8000/segment
curl -F "files=@series.zip" localhost:8000/segment
curl -F "files=@scan.nii.gz" localhost:8000/segment/nifti -o spleen_mask.nii.gz -D -
```

The build expects `models/spleen_unet3d.onnx` and `models/model_meta.json`, produced by `scripts/export_onnx.py`. The image installs only `requirements-api.txt` (NumPy, SciPy, nibabel, pydicom, ONNX Runtime, FastAPI): no PyTorch.

`POST /segment` accepts one NIfTI file, one zip of DICOM files, or several DICOM files, and returns JSON with `volume_ml`, `voxel_count`, `spleen_detected`, `spacing_mm`, `inference_seconds` and the mask as a base64 gzip NIfTI in the input grid. `POST /segment/nifti` returns the mask file directly with the volume in the `X-Spleen-Volume-mL` header.

## Tests

```bash
pytest -q
pytest -q -m slow
```

The fast suite uses synthetic volumes with the same structure as the real data (anisotropic spacing, permuted axes, synthetic DICOM series) and covers preprocessing and its inverse, train/inference parity, split leakage, Dice and HD95 on cases with known answers, bootstrap, sliding window, the full ONNX pipeline with a stub model, DICOM loading, the API, and the absence of PyTorch in the serving stack. The `slow` test trains tiny 2D and 3D models on a synthetic MSD-shaped dataset and runs every script end to end, including resume, the test-set lock, ONNX parity and report generation.

## Layout

```
src/spleenseg/    preprocessing, sliding window, metrics, ONNX inference, API (no PyTorch)
src/spleentrain/  models, datasets, training loop (PyTorch, MONAI)
scripts/          data preparation, training, evaluation, export, error analysis, reports
tests/            pytest suite
notebooks/        Kaggle runner
```

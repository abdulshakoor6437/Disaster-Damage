# Merged-Blob Splitting Experiment

## Scope

Evaluation only; no training was performed. The test folder was not opened or used. `best_model.pth`, `test_results.json`, and the official detector weights were not changed. No Git push was performed.

Used the exact 93 scene IDs from `VALIDATION_E2E.json`. The same per-event sample was divided into even and odd ranks within each event, giving the same held-out confirmation split. The baseline is the current official argmax detector output with no watershed splitting.

The optional splitter uses a Euclidean distance transform, local distance maxima, and OpenCV watershed. The grid searched minimum peak distances of 8, 12, and 16 pixels. Polygon matching is one-to-one Hungarian matching at mask IoU ≥ 0.50.

## Even-half search

| Minimum distance | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 | Predicted | Matches |
|---:|---:|---:|---:|---:|---:|---:|
| 8 px | 75.89% | 25.87% | 37.86% | 30.74% | 6385 | 1652 |
| 12 px | 77.27% | 32.74% | 41.54% | 36.62% | 5538 | 1813 |
| 16 px | 77.88% | 38.22% | 44.25% | 41.02% | 5052 | 1931 |

Selected on the even half: **16 px** (polygon F1 41.02%).

## Odd-half confirmation

| Setting | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 |
|---|---:|---:|---:|---:|
| Default, no splitting | 79.03% | 42.50% | 39.66% | 41.03% |
| Watershed, 16 px | 76.31% | 39.57% | 38.48% | 39.02% |

Polygon F1 improved on confirmation: **False**. Pixel F1 change: **-2.72 points** (allowed drop: at most 1.00 point). The splitting experiment was **not kept**.

## Overall and per-event results

The ‘after’ columns show the active pipeline. If the confirmation rule failed, they remain equal to the default baseline.

| Event | Scenes | Before precision | Before recall | Before F1 | Candidate precision | Candidate recall | Candidate F1 | After precision | After recall | After F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| guatemala-volcano | 3 | 63.74% | 63.04% | 63.39% | 53.54% | 57.61% | 55.50% | 63.74% | 63.04% | 63.39% |
| hurricane-florence | 10 | 65.82% | 58.43% | 61.90% | 46.32% | 49.44% | 47.83% | 65.82% | 58.43% | 61.90% |
| hurricane-harvey | 10 | 59.40% | 70.77% | 64.59% | 41.91% | 61.87% | 49.97% | 59.40% | 70.77% | 64.59% |
| hurricane-matthew | 10 | 30.56% | 33.33% | 31.88% | 32.03% | 32.90% | 32.46% | 30.56% | 33.33% | 31.88% |
| hurricane-michael | 10 | 67.87% | 71.89% | 69.82% | 54.83% | 67.94% | 60.68% | 67.87% | 71.89% | 69.82% |
| mexico-earthquake | 10 | 35.23% | 39.14% | 37.08% | 32.23% | 38.47% | 35.07% | 35.23% | 39.14% | 37.08% |
| midwest-flooding | 10 | 31.47% | 44.55% | 36.89% | 26.85% | 39.60% | 32.00% | 31.47% | 44.55% | 36.89% |
| palu-tsunami | 10 | 40.44% | 29.22% | 33.92% | 38.30% | 28.50% | 32.68% | 40.44% | 29.22% | 33.92% |
| santa-rosa-wildfire | 10 | 73.78% | 84.91% | 78.96% | 63.08% | 78.25% | 69.85% | 73.78% | 84.91% | 78.96% |
| socal-fire | 10 | 31.58% | 67.42% | 43.01% | 35.71% | 67.42% | 46.69% | 31.58% | 67.42% | 43.01% |
| **Overall** | **93** | **43.55%** | **42.80%** | **43.17%** | **38.95%** | **40.88%** | **39.89%** | **43.55%** | **42.80%** | **43.17%** |

## Post-processing time

At the selected distance, mean watershed post-processing time was **0.0399 seconds per scene** versus **0.0111 seconds** for the default contour step, an extra **0.0288 seconds per scene**. Detector neural-network inference is excluded from these values.

SHA-256 hashes for `best_model.pth`, `test_results.json`, and `detector_weights/xview2_localization.h5` matched before and after: **True**.

## Dashboard push-safety and launch checks

`git ls-files detector_weights` reported `detector_weights/xview2_localization.h5` and `detector_weights/xview2_mean.npy` as tracked. Because detector files are already tracked, `detector_weights/` was not added to `.gitignore`. Candidate `.npz` checkpoints remain ignored by the existing `*.npz` rule.

With `DAMAGE_DASHBOARD_HIDE_DETECTOR=1`, Streamlit returned HTTP 200 at `/_stcore/health`, the server log contained no traceback, and AppTest showed Sample scenes with no exception. Upload mode offered only `Upload xBD JSON` and showed `Automatic building detection is only available in the local version.` A sample-scene prediction for `hurricane-florence_00000095` produced 41 building predictions.

With detector files available, the normal headless server returned HTTP 200 with no traceback. AppTest showed the Automatic detection option and the required persistent warning. Running the automatic detector plus frozen classifier on `hurricane-florence_00000095` produced 35 detected polygons and 35 damage predictions.

No files were removed from Git, and no push was performed.

# End-to-End Validation Evaluation

## Scope and safeguards

Evaluation only. No training or fine-tuning was run. The test folder was not opened or used. The frozen classifier (`best_model.pth`) and official xView2 detector checkpoint were read-only; `test_results.json` was not changed. No Git push was performed.

The official detector was probably trained on xBD training images, so validation results may be optimistic.

## Scenes and runtime

Projected full-validation detector time was 127.4 minutes, above 90 minutes. Used a unique, event-balanced sample of 93 scenes: 10 per event where available, and all 3 Guatemala-volcano scenes (that event has only 3 validation scenes).

All 420 scenes are listed in `outputs/val_split.json`; the report evaluated 93 scenes.

Average official detector time on the five timed 1024×1024 scenes: **18.21 seconds per scene**. Projected time for all 420 scenes: **127.4 minutes**.
Measured peak process working set: **6101.0 MiB** (Windows working set sampled every 100 ms).

| Timed scene | Size | Detector seconds |
|---|---:|---:|
| guatemala-volcano_00000013 | 1024×1024 | 18.75 |
| guatemala-volcano_00000018 | 1024×1024 | 18.05 |
| guatemala-volcano_00000024 | 1024×1024 | 18.78 |
| hurricane-florence_00000044 | 1024×1024 | 17.21 |
| hurricane-florence_00000156 | 1024×1024 | 18.23 |

## Localization

Metrics pool building pixels across scenes. Polygon matches are one-to-one Hungarian assignments with mask IoU ≥ 0.50.

Retained post-processing setting: `p>=0.50_area>=128` (`p ≥ 0.50`, minimum area 128 px²).

| Event | Scenes | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 | GT polygons | Predictions | Matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| guatemala-volcano | 3 | 78.08% | 84.38% | 58.70% | 69.23% | 92 | 64 | 54 |
| hurricane-florence | 10 | 77.72% | 87.93% | 57.30% | 69.39% | 89 | 58 | 51 |
| hurricane-harvey | 10 | 81.08% | 76.68% | 69.29% | 72.80% | 674 | 609 | 467 |
| hurricane-matthew | 10 | 58.92% | 58.29% | 26.62% | 36.55% | 924 | 422 | 246 |
| hurricane-michael | 10 | 85.96% | 85.31% | 70.16% | 77.00% | 811 | 667 | 569 |
| mexico-earthquake | 10 | 78.12% | 59.45% | 36.56% | 45.28% | 3408 | 2096 | 1246 |
| midwest-flooding | 10 | 72.61% | 72.22% | 38.61% | 50.32% | 101 | 54 | 39 |
| palu-tsunami | 10 | 79.38% | 64.86% | 27.53% | 38.66% | 3741 | 1588 | 1030 |
| santa-rosa-wildfire | 10 | 83.05% | 92.97% | 83.51% | 87.99% | 570 | 512 | 476 |
| socal-fire | 10 | 66.77% | 59.38% | 64.04% | 61.62% | 89 | 96 | 57 |
| **Overall** | **93** | **79.23%** | **68.68%** | **40.34%** | **50.83%** | **10499** | **6166** | **4235** |

## Post-processing search

Searched building-probability thresholds 0.35, 0.50, and 0.65 with minimum contour areas 0, 32, and 128 px² on the even half. Merged-blob splitting was not searched because it is not implemented in the current detector.

| Even-half setting | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 |
|---|---:|---:|---:|---:|
| p>=0.35_area>=0 | 83.68% | 44.10% | 45.62% | 44.85% |
| p>=0.35_area>=32 | 83.69% | 63.03% | 45.60% | 52.92% |
| p>=0.35_area>=128 | 83.48% | 71.52% | 43.10% | 53.79% |
| p>=0.50_area>=0 | 80.62% | 44.86% | 47.23% | 46.01% |
| p>=0.50_area>=32 | 80.59% | 60.76% | 47.23% | 53.15% |
| p>=0.50_area>=128 | 80.19% | 70.24% | 45.10% | 54.93% |
| p>=0.65_area>=0 | 76.18% | 41.03% | 43.68% | 42.31% |
| p>=0.65_area>=32 | 76.09% | 54.34% | 43.65% | 48.41% |
| p>=0.65_area>=128 | 75.43% | 64.34% | 42.37% | 51.09% |

| Odd-half confirmation | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 |
|---|---:|---:|---:|---:|
| Default | 79.03% | 42.50% | 39.66% | 41.03% |
| Best even-half candidate: p>=0.50_area>=128 | 78.25% | 67.39% | 36.95% | 47.73% |

Candidate kept after confirmation: **yes**. Retained setting: `p>=0.50_area>=128`.

## End-to-end damage classification

Detected polygons were cropped from both pre- and post-disaster images using the dashboard's exact 64×64 crop and ImageNet normalization code. Detected polygons were matched to real outlines at mask IoU ≥ 0.50, one-to-one. Macro-F1 averages the four damage-class F1 values, assigning zero to a class with no true or predicted samples.

| Input to frozen classifier | Buildings scored | Accuracy | Macro-F1 | Correct / real labeled buildings | Share of real labeled buildings |
|---|---:|---:|---:|---:|---:|
| Detector polygons, among matched labeled buildings | 4193 | 83.23% | 75.33% | 3490 / 10370 | 33.65% |
| Real outlines from same scenes | 10370 | 83.87% | 73.59% | 8697 / 10370 | 83.87% |

### Confusion matrices

Rows are true labels; columns are predicted labels. Class order: `no-damage`, `minor-damage`, `major-damage`, `destroyed`.

**Detected polygons that matched a labeled real building**

```text
[[2390, 299, 105, 98], [20, 245, 72, 15], [12, 48, 338, 16], [8, 3, 7, 517]]
```

**Real-outline crops**

```text
[[6210, 548, 218, 470], [27, 596, 120, 41], [15, 113, 503, 76], [11, 25, 9, 1388]]
```

## File sizes

Every file found under `detector_weights/` (recursive):

| File | Bytes | MiB |
|---|---:|---:|
| `detector_weights\xview2_localization.h5` | 69237143 | 66.03 |
| `detector_weights\xview2_localization_finetune_full.json` | 905 | 0.00 |
| `detector_weights\xview2_localization_finetune_v1.json` | 833 | 0.00 |
| `detector_weights\xview2_localization_finetune_v2.json` | 836 | 0.00 |
| `detector_weights\xview2_localization_finetune_v2_validation.json` | 1309 | 0.00 |
| `detector_weights\xview2_localization_finetune_validation.json` | 1311 | 0.00 |
| `detector_weights\xview2_localization_finetuned_v1.npz` | 69237068 | 66.03 |
| `detector_weights\xview2_localization_finetuned_v2.npz` | 69237577 | 66.03 |
| `detector_weights\xview2_localization_fulltrain_v3.npz` | 69235640 | 66.03 |
| `detector_weights\xview2_localization_fulltrain_validation.json` | 1308 | 0.00 |
| `detector_weights\xview2_mean.npy` | 140 | 0.00 |

Tracked repository content excluding paths inside test directories: **144522029 bytes (137.83 MiB)** across 79 tracked files. This is a logical, uncompressed size; it excludes `.git` metadata and is not Git's compressed transfer size. Untracked files are not counted.

Candidate `.npz` checkpoints match the existing `.gitignore` rule `*.npz` (verified with `git check-ignore`). No `.gitignore` change was needed.

## Integrity

SHA-256 checks before and after evaluation matched for `best_model.pth`, `test_results.json`, and `detector_weights/xview2_localization.h5`: **True**.

No test folder files were opened or used. No Git push was performed.

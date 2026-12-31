# Final Automatic Pipeline Test-Sample Evaluation

## Scope and frozen settings

This is a **185-scene sample, not the full test set**. Scenes were selected with seed 2025, taking up to 20 sorted-name scene IDs per disaster event. The frozen official xView2 detector and frozen `best_model.pth` classifier were evaluated without training or tuning.

Post-processing was fixed to the setting retained in `VALIDATION_E2E.md`: building probability ≥ 0.50 and minimum polygon area 128 px². Merged-blob splitting was not applied because `VALIDATION_SPLIT.md` says it was not kept. False-alarm correction was disabled.

The test directory was enumerated for scene names; only the sampled scenes' images and annotations were opened for evaluation. `test_results.json` was not changed. No Git push was performed.

## Sample and runtime

| Disaster event | Scenes |
|---|---:|
| guatemala-volcano | 5 |
| hurricane-florence | 20 |
| hurricane-harvey | 20 |
| hurricane-matthew | 20 |
| hurricane-michael | 20 |
| mexico-earthquake | 20 |
| midwest-flooding | 20 |
| palu-tsunami | 20 |
| santa-rosa-wildfire | 20 |
| socal-fire | 20 |

Average detector time: **16.82 seconds per scene**. Average full per-scene evaluation time: **18.21 seconds**.

## Localization

Pixel F1 is pooled across pixels. Polygon matching uses one-to-one Hungarian assignment at mask IoU ≥ 0.50.

| Disaster event | Scenes | Pixel F1 | Polygon precision | Polygon recall | Polygon F1 | Ground truth | Predicted | Matched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| guatemala-volcano | 5 | 58.81% | 50.00% | 43.75% | 46.67% | 32 | 28 | 14 |
| hurricane-florence | 20 | 81.40% | 93.53% | 70.84% | 80.62% | 367 | 278 | 260 |
| hurricane-harvey | 20 | 82.41% | 74.11% | 69.95% | 71.97% | 1494 | 1410 | 1045 |
| hurricane-matthew | 20 | 52.66% | 67.32% | 24.47% | 35.89% | 842 | 306 | 206 |
| hurricane-michael | 20 | 82.52% | 84.38% | 72.11% | 77.76% | 1011 | 864 | 729 |
| mexico-earthquake | 20 | 77.43% | 51.58% | 34.32% | 41.21% | 5126 | 3410 | 1759 |
| midwest-flooding | 20 | 83.96% | 78.95% | 50.75% | 61.78% | 266 | 171 | 135 |
| palu-tsunami | 20 | 79.33% | 71.10% | 45.86% | 55.75% | 5842 | 3768 | 2679 |
| santa-rosa-wildfire | 20 | 83.05% | 87.24% | 75.52% | 80.96% | 715 | 619 | 540 |
| socal-fire | 20 | 80.06% | 80.09% | 56.71% | 66.40% | 298 | 211 | 169 |
| **Overall** | **185** | **79.50%** | **68.11%** | **47.12%** | **55.70%** | **15993** | **11065** | **7536** |

## Damage classification

| Evaluation | Buildings | Accuracy | Macro-F1 | Correct / real labeled buildings | Share of real labeled buildings |
|---|---:|---:|---:|---:|---:|
| Detector polygons matched to labeled real buildings | 7412 | 78.72% | 64.81% | 5835 / 15664 | 37.25% |
| Classifier on real outlines | 15664 | 78.80% | 62.02% | 12344 / 15664 | 78.80% |

### Confusion matrices

Class order: `no-damage, minor-damage, major-damage, destroyed`; rows are true labels and columns are predictions.

**Detected polygons, matched buildings**

```text
[[4492, 453, 365, 341], [41, 263, 139, 37], [31, 59, 618, 44], [12, 7, 48, 462]]
```

**Real-outline crops**

```text
[[9980, 784, 678, 1018], [76, 508, 211, 118], [87, 90, 823, 125], [24, 18, 91, 1033]]
```

## Damage mix

Shares are among all classifier predictions from detected polygons and all real labeled building outlines, respectively.

| Class | Predicted detected polygons | Predicted share | Real labeled buildings | Real share |
|---|---:|---:|---:|---:|
| no-damage | 7084 | 64.02% | 12460 | 79.55% |
| minor-damage | 1026 | 9.27% | 913 | 5.83% |
| major-damage | 1563 | 14.13% | 1125 | 7.18% |
| destroyed | 1392 | 12.58% | 1166 | 7.44% |

## What was not measured

This report does not describe performance on the full test set; it uses only the saved sample. No test-set metrics beyond these selected scenes were measured.

SHA-256 checks for `best_model.pth`, `test_results.json`, and the official detector checkpoint matched before and after: **True**.

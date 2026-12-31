# Project Work Report

## Overview

Completed the dashboard upload and automatic building-detection work, then ran three detector fine-tuning trials. The latest trial used the training data at `path\to\xbd\train`.

## Dashboard work

- Kept sample-scene mode available.
- Added upload support for pre-disaster images, post-disaster images, and xBD building-polygon JSON.
- Routed uploaded and sample scenes through the same damage-prediction flow.
- Added input size checks, clear JSON validation errors, a warning for images other than 1024×1024, and working result tabs.
- Added automatic building detection and a polygon overlay using the official xView2 localization checkpoint.
- Kept the damage classifier architecture, preprocessing, and weights unchanged.

## Detector training

The full-split fine-tuning trial started from the official xView2 localization checkpoint and trained on `outputs/train_split.json` only. Validation scenes were excluded.

| Item | Result |
|---|---:|
| Scenes selected from training split | 2,379 |
| Scenes with usable building polygons | 1,945 |
| Empty-outline scenes skipped | 434 |
| Patch size | 128 pixels |
| Batch size | 4 |
| Learning rate | 0.000002 |
| Training updates | 587 |
| CPU training time | About 53 minutes |

## Held-out localization comparison

Compared one scene from each of the ten events in `outputs/val_split.json`. Polygons were matched one-to-one using mask IoU ≥ 0.50. This is a ten-scene subset of the 420-scene validation split.

| Checkpoint | Ground truth | Predicted | Matched | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Official baseline | 1,244 | 1,297 | 634 | 0.489 | 0.510 | **0.499** |
| Fine-tuned candidate v1 | 1,244 | 1,287 | 597 | 0.464 | 0.480 | 0.472 |
| Fine-tuned candidate v2 | 1,244 | 1,223 | 578 | 0.473 | 0.465 | 0.469 |
| Full-split candidate v3 | 1,244 | 1,262 | 555 | 0.440 | 0.446 | 0.443 |

The fine-tuned candidates did not outperform the official baseline on this validation subset. The dashboard therefore continues to load the official detector weights. Candidate weights and comparison summaries remain saved separately.

## Damage classifier and test results

The trained Siamese ResNet18 damage classifier uses 64×64 pre/post building crops and is saved as `best_model.pth`; it was not retrained or changed during the detector fine-tuning trials. Its separate balanced validation-crop result remains accuracy 0.7488 and macro-F1 0.7468; this measures classification when building outlines are supplied and does not include detector misses.

The classifier's balanced test result was 75.0% accuracy and 0.748 macro-F1. On the separate 185-scene image-only test sample, polygon recall was 47.1%, and 37.3% of real labeled buildings were found and correctly rated. No test-set evaluation was run as part of the detector fine-tuning trials; these separate test results are summarized in README.md. `best_model.pth` and `test_results.json` were left unchanged during those trials.

## Main artifacts

- `dashboard.py` — Streamlit dashboard with upload and automatic detection modes.
- `building_detector.py` and `xview2_unet.py` — detector integration and model code.
- `fine_tune_localizer_full.py` — full training-split fine-tuning script.
- `detector_weights/xview2_localization_fulltrain_v3.npz` — full-split candidate checkpoint.
- `detector_weights/xview2_localization_finetune_full.json` — training configuration and run summary.
- `detector_weights/xview2_localization_fulltrain_validation.json` — held-out comparison for candidate v3.
- `VALIDATION_REPORT.md` — detailed validation and classifier results.

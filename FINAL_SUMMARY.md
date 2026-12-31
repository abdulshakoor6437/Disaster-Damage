# Final Summary — xBD Building Damage Assessment

> Every number below was measured directly on this machine. The damage classifier was trained as a Siamese ResNet18 on 64×64 building crops and saved as `best_model.pth`; the Siamese U-Net code remains untrained experimental code.

## 1. Step 0 — Data and Hardware Check (Blockers Found)

### Dataset Status (initial inventory)
- `path\to\xbd\train` **did not exist** at the time of this initial inventory.
- Inside this repository:
  - `train\images\`: **521 PNGs** (235 pre + 286 post) → only **23 complete pre/post pairs** (0.82% of the expected ~2,799 pairs).
  - `train\labels\`: **5,598 JSONs** (2,799 pre + 2,799 post) — complete!
  - `train_images_labels_targets\train\images\`: same **521 PNGs** (23 pairs in that inventory); `labels\`: **5,598 JSONs**; `targets\`: **0 files**.
- **Root cause identified:** `train_images_labels_targets.tar` (8,381,754,539 bytes / 7.81 GB) is actually a **gzip-compressed tar** (`.tar.gz`, magic bytes `1F 8B 08 00`). Running `gzip -t` failed with:
  - `gzip: train_images_labels_targets.tar: invalid compressed data--crc error`
  - `gzip: train_images_labels_targets.tar: invalid compressed data--length error`
  - Both Windows `bsdtar` and GNU `tar` stopped after listing 6,122 entries (~1.00 GB uncompressed: 5,598 JSONs + 521 PNGs, 0 targets). This was a local-training blocker for that archive snapshot, not for the separately trained classifier or its saved test results.

### Hardware Status
- **CPU:** Intel(R) Core(TM) i5-10310U @ 1.70 GHz (4 cores, 8 logical processors)
- **RAM:** 15.61 GB total (`16,368,112 KB`), ~4.27 GB free at check time
- **GPU:** Intel(R) UHD Graphics (integrated, no NVIDIA GPU, no `nvidia-smi`, no CUDA)
- **Python:** The initial inventory did not detect a working Python 3 installation; a working Python 3 environment is now available for the project.

I stopped before training the experimental Siamese U-Net; separately, the Siamese ResNet18 damage classifier was trained and saved as `best_model.pth`.

### Test Data Rules Verified
- The classifier was tested once on the balanced test set (75.0% accuracy, macro-F1 0.748); the image-only pipeline was evaluated on a saved 185-scene test sample, with 47.1% polygon recall and 37.3% of real labeled buildings both found and correctly rated.
- `evaluate.py` supports `--split test --test-dir path\\to\\xbd\\test`.

---

## 2. Step 1 — Training Data Analysis (Measured from all 5,598 JSON labels)

- **Folder structure & naming:** `train/images/{disaster}_{id}_{pre|post}_disaster.png`, `train/labels/{disaster}_{id}_{pre|post}_disaster.json`.
- **Complete label pairs per disaster event (2,799 total across 10 events):**
  - `socal-fire`: 823 | `hurricane-michael`: 343 | `hurricane-florence`: 319 | `hurricane-harvey`: 319 | `midwest-flooding`: 279 | `hurricane-matthew`: 238 | `santa-rosa-wildfire`: 226 | `mexico-earthquake`: 121 | `palu-tsunami`: 113 | `guatemala-volcano`: 18.
- **Complete image+label pairs in the initial inventory (23 total):**
  - `hurricane-michael`: 7 | `socal-fire`: 6 | `hurricane-florence`: 3 | `hurricane-harvey`: 2 | `santa-rosa-wildfire`: 2 | `hurricane-matthew`: 1 | `midwest-flooding`: 1 | `palu-tsunami`: 1.
- **Scenes parsed:** 2,799 post-disaster JSONs (2,283 scenes contain ≥1 building polygon; 516 are background-only).
- **Building counts (162,787 total polygons):**
  - `no-damage`: **117,426** (72.13% of all / **73.49%** of 4 damage classes)
  - `minor-damage`: **14,980** (9.20% of all / **9.37%** of 4 damage classes)
  - `major-damage`: **14,161** (8.70% of all / **8.86%** of 4 damage classes)
  - `destroyed`: **13,227** (8.13% of all / **8.28%** of 4 damage classes)
  - `un-classified`: **2,993** (1.84% of all — excluded from the 4 damage classes; optionally included in binary building mask)
- **Building polygon area (pixels², n = 162,787):**
  - `min`: 2.79 | `p1`: 44.06 | `p5`: 88.24 | `p10`: 133.47 | `p25`: 279.54 | `median`: **658.11** | `p75`: 1,241.32 | `p90`: 1,926.03 | `p95`: 2,664.96 | `p99`: 6,416.25 | `max`: 398,179.12 | `mean`: **1,024.51**.

### How these findings drove model & training choices
The following U-Net training design notes describe untrained experimental code, not the saved ResNet18 classifier.

1. **Severe class imbalance (~9:1 no-damage vs destroyed):** inverse-sqrt class weights computed from training masks only + weighted CE (or optional Focal loss) + **softmax** multi-class Dice loss.
2. **Small building footprints (median ~26×26 px):** high-resolution 512×512 random crops during training, U-Net skip connections with `[pre, post, |pre - post|]`, and **full 1024×1024** validation/evaluation (avoiding center-crop blind spots).
3. **Skewed disaster event sizes:** fixed-seed (2025) 85/15 split stratified by disaster event (on the full 2,799 pairs, this produces ~2,379 train / ~420 validation pairs, well above the 200-pair minimum).
4. **Empty rare-class scenes:** global dataset-level TP/FP/FN aggregation for localization F1, per-class damage F1, harmonic mean, and xView2 score.

---

## 3. Code Upgrades & Bug Fixes Applied

Compared to the earlier draft scripts in this folder, the updated pipeline fixes several critical issues:

1. **Multi-class Dice loss bug (`train.py`):** Previously called `torch.sigmoid()` on the 5-class damage logits. Fixed to `F.softmax(logits, dim=1)`.
2. **Inflated validation F1 bug (`train.py`, `evaluate.py`):** Previously averaged per-image F1, which scored `1.0` for any image with zero ground-truth pixels of a rare class. Replaced with `MetricAccumulator`, accumulating global dataset-level TP, FP, FN.
3. **Validation crop bug (`dataset.py`, `train.py`, `evaluate.py`):** Validation and evaluation now run at **full 1024×1024 resolution** by default instead of center-cropping away 75% of every scene.
4. **Missing Stage B full training run (`train.py`):** Now runs 3 short tuning runs (`lr`, `damage_loss_weight`, `crop`), selects the winner on validation xView2 score only, and then executes 1 full training run with early stopping (patience 8).
5. **CLI mismatch (`evaluate.py` vs `README.md`):** Fixed so `evaluate.py --split test --test-dir path\\to\\xbd\\test --out outputs/test_evaluation` works cleanly when you run it once at the end.
6. **Model flexibility (`model.py`):** Supports `resnet34`, `resnet50`, and `efficientnet_b0` via `timm` with automatic fallback to `torchvision.models`, plus spatial `Dropout2d` and differential encoder/decoder LR helpers.
7. **Mask caching & readable visuals (`dataset.py`, `eda.py`, `evaluate.py`, `predict.py`):** Added optional PNG mask caching for faster GPU epochs, RGB color-coded damage masks, row-normalized confusion matrix heatmap with counts and recall %, and 4-panel sample predictions.
8. **Earlier notebook reference:** The Kaggle GPU notebook mentioned in earlier project notes is not present in this repository and is not needed to use the saved classifier.

---

## 4. Planned fit checks for the untrained experimental U-Net

- **Every epoch** prints train loss, val loss, localization F1, damage harmonic F1, and xView2 score, plus flags `[WARN: val loss rising]` whenever val loss rises >8% above its minimum while train loss falls.
- **At the end of each run**, `diagnose_fit()` inspects the loss and xView2 curves in plain English and reports whether the run is healthy, overfitting (raise `--dropout` / `--weight-decay`), or underfitting (try `--backbone resnet50` / `efficientnet_b0`, higher `--lr`, or more epochs).
- **Early stopping** (patience 8) tracks validation xView2 score and saves only the single best checkpoint (`outputs/best_model.pth`).
- **Plots saved to `outputs/plots/`:** loss curves, xView2/localization curves, per-class damage F1 curves, and LR schedule.

---

## 5. Using the Saved Classifier

1. Use the trained `best_model.pth` classifier with the dashboard commands in [README.md](README.md); inference does not require retraining or the damaged local archive snapshot.
2. Automatic building detection is a separate local option that requires the detector files and `requirements-local.txt`.
3. The Siamese U-Net remains untrained experimental code; the classifier and image-only pipeline test evaluations have already been run.

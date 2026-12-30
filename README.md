# xBD Building Damage Assessment (Siamese U-Net)

End-to-end paired pre/post satellite imagery pipeline for building localization and 4-level damage classification (`no-damage`, `minor-damage`, `major-damage`, `destroyed`) on the **xBD (xView2)** dataset.

> **Strict Test-Set Hygiene:** Training, EDA, splitting, and hyperparameter tuning use **only** the training folder (`C:\xbd\train` by default). The test folder (`C:\xbd\test`) is never read by any training script and is only accessed by `evaluate.py` when you explicitly run `--split test`.

---

## Project Files

| File | Purpose |
| --- | --- |
| `dashboard.py` | Streamlit dashboard for Siamese ResNet18 building-crop predictions, scene inspection, event summaries, and per-scene reporting. |
| `.streamlit/config.toml` | Dark Streamlit theme for the dashboard. |
| `dataset.py` | Pair discovery, fixed-seed event-stratified 85/15 split, polygon rasterizer, mask cache, synchronized augmentations, and class weights. |
| `model.py` | Shared pretrained Siamese U-Net (`resnet34`, `resnet50`, or `efficientnet_b0`) with `[pre, post, \|pre - post\|]` fusion and two heads (binary building + 5-class damage). |
| `eda.py` | Step 1 training-only EDA: pair counts, per-event counts, class imbalance, polygon area stats, plots, and sample pre/post/mask PNGs. |
| `train.py` | Step 0 checks, Step 2 split, Step 4 3 short tuning runs + 1 full run with AMP, grad clipping, warmup+cosine schedule, dropout, early stopping (patience 8), overfitting/underfitting diagnostics. |
| `evaluate.py` | Step 5 global dataset-level xView2 metrics (localization F1, 4 damage F1s, harmonic mean, xView2 score), row-normalized confusion matrix, and 8 RGB sample predictions. |
| `predict.py` | Run inference on a single pre/post pair and export color-coded damage map, building mask, and side-by-side overlay PNG. |
| `xbd_damage_assessment_kaggle.ipynb` | Ready-to-run self-contained **Kaggle GPU notebook** with a single `TRAIN_DIR` variable at the top. |

## Building Damage Dashboard

Install the project dependencies, place `best_model.pth` in the project folder, and start the dashboard:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

The dashboard defaults to `~/Downloads/test_images_labels_targets/test`. Use the sidebar to select a different data folder. If `calib.json` with a four-class `prior` is present beside the model, the optional false-alarm correction slider is shown.

---

## Option A: Run on Kaggle's Free GPU (Recommended)

This laptop has only an **Intel(R) UHD Graphics** integrated GPU (no NVIDIA/CUDA GPU) and no working Python 3 installation. Training a full xBD Siamese U-Net is strongly recommended on Kaggle's free **T4 / P100 GPU**:

1. Create a new Kaggle Notebook and enable **Accelerator → GPU T4 x2** (or **P100**) and **Internet → On** (to download ImageNet encoder weights).
2. Attach a complete xBD dataset (containing `train/images` with ~5,598 PNGs and `train/labels` with ~5,598 JSONs).
3. Upload and open [xbd_damage_assessment_kaggle.ipynb](xbd_damage_assessment_kaggle.ipynb).
4. Edit **only one variable** in Cell 1:
   ```python
   TRAIN_DIR = "/kaggle/input/<your-xbd-dataset>/train"
   ```
5. Click **Run All**. All outputs (`best_model.pth`, `config.json`, `train_split.json`, `val_split.json`, `plots/`, `validation/`) are saved under `/kaggle/working/outputs/`.

---

## Option B: Run Locally on a CUDA Workstation

### 1. Fix the training data first
Ensure `C:\xbd\train` contains:
- `images\` (~5,598 PNG files, 2,799 pre/post pairs)
- `labels\` (~5,598 JSON files)
- `targets\` (optional; masks are rasterized directly from `labels\`)

> **Important:** The local `train_images_labels_targets.tar` archive in this folder is actually a gzip-compressed `.tar.gz` file and failed `gzip -t` with a CRC/length error, yielding only 521 PNGs (23 complete pairs). Re-download or copy an intact archive before training.

### 2. Install dependencies (Python 3.10+ with CUDA PyTorch)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Step 1 — Training data EDA
```powershell
python eda.py --data-dir C:\xbd\train
```

### 4. Step 2 & 4 — Stratified split, 3 tuning runs, and full training
```powershell
python train.py --data-dir C:\xbd\train --backbone resnet34 --loss ce --runs 3 --tune-epochs 8 --epochs 50 --crop 512 --batch 4
```
Useful flags if overfitting or underfitting appears:
- **Underfitting:** `--backbone resnet50` or `--backbone efficientnet_b0`, higher `--lr 2e-4`, or more `--epochs 70`
- **Overfitting:** raise `--dropout 0.3` and `--weight-decay 5e-4`
- **Severe class imbalance:** try `--loss focal`
- **Different local path:** `--data-dir train`

### 5. Step 5 — Validation metrics (validation split only)
```powershell
python evaluate.py --split val_split.json --out outputs/validation
```

### 6. Single-pair prediction
```powershell
python predict.py C:\xbd\train\images\example_pre_disaster.png C:\xbd\train\images\example_post_disaster.png --out outputs/prediction.png
```

### 7. Final test evaluation (run ONCE at the very end by you)
This script is provided but was **never** run during development:
```powershell
python evaluate.py --split test --test-dir C:\xbd\test --out outputs/test_evaluation
```
Do not use test results to tune or revise the model.

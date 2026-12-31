"""Step 5: Evaluate a saved Siamese U-Net checkpoint on validation (default) or test.

STRICT RULE:
- Default mode evaluates ONLY outputs/val_split.json (validation split).
- Test mode (--split test) reads `path\\to\\xbd\\test` (or --test-dir / XBD_TEST_DIR) ONLY when
  explicitly invoked by the user at the very end. Do NOT run test mode during development.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import CLASSES, XBDPairs, colorize_damage, discover_pairs
from model import SiameseUNet
from train import MetricAccumulator

DEFAULT_TEST_DIR = Path(os.environ.get("XBD_TEST_DIR", Path(__file__).resolve().parent / "test"))


def save_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    """Save a readable 5x5 confusion matrix with row-normalized percentages."""
    labels = ["bg", "no-dmg", "minor", "major", "destroyed"]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = 100.0 * cm / row_sums

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(range(5))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Damage Confusion Matrix (row-normalized %)")

    for i in range(5):
        for j in range(5):
            color = "white" if cm_pct[i, j] > 50 else "black"
            ax.text(j, i, f"{cm_pct[i, j]:.1f}%\n({cm[i, j]:,})", ha="center", va="center", color=color, fontsize=7.5)

    plt.colorbar(im, ax=ax, label="Recall (%)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_sample_figure(
    row: Dict[str, str],
    pre_rgb: np.ndarray,
    post_rgb: np.ndarray,
    true_mask: np.ndarray,
    pred_mask: np.ndarray,
    out_path: Path,
) -> None:
    """Save a 4-panel figure: Pre | Post | Ground Truth | Prediction."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    axes[0].imshow(pre_rgb)
    axes[0].set_title(f"Pre\n{row['id']}")
    axes[1].imshow(post_rgb)
    axes[1].set_title("Post")
    axes[2].imshow(colorize_damage(true_mask))
    axes[2].set_title("Ground Truth")
    axes[3].imshow(colorize_damage(pred_mask))
    axes[3].set_title("Predicted\n(G=no, Y=min, O=maj, R=dest)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _unnormalize(img_t: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    arr = img_t.detach().cpu().numpy() * std + mean
    return np.clip(arr.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate saved Siamese U-Net checkpoint.")
    ap.add_argument(
        "--split",
        default="val_split.json",
        help="Saved split JSON inside outputs/ (default: val_split.json), or 'test' for final test evaluation.",
    )
    ap.add_argument("--test-dir", default=None, help="Override path to xBD test dir (used only with --split test)")
    ap.add_argument("--checkpoint", default="outputs/best_model.pth", help="Path to best_model.pth")
    ap.add_argument("--out", default="outputs/validation", help="Output folder for metrics, confusion matrix, samples")
    ap.add_argument("--samples", type=int, default=8, help="Number of sample prediction figures to save")
    ap.add_argument("--threshold", type=float, default=0.5, help="Binary building probability threshold")
    ap.add_argument("--crop", type=int, default=0, help="0 = full 1024x1024 evaluation (recommended)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint and reconstruct model architecture
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    settings = ck.get("settings", {})
    backbone = settings.get("backbone", "resnet34")
    dropout = float(settings.get("dropout", 0.2))

    # Load split rows (test directory is ONLY read if user explicitly passes --split test)
    if args.split.lower() == "test":
        test_root = Path(args.test_dir) if args.test_dir else DEFAULT_TEST_DIR
        print(f"Explicit test evaluation mode on: {test_root}")
        rows = discover_pairs(test_root)
    else:
        split_path = Path(args.split)
        if not split_path.is_file():
            split_path = Path("outputs") / args.split
        rows = json.loads(split_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseUNet(backbone=backbone, pretrained=False, dropout=dropout).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    eval_crop = args.crop if args.crop > 0 else None
    ds = XBDPairs(rows, crop=eval_crop, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    acc_raw = MetricAccumulator()
    acc_masked = MetricAccumulator()
    saved_samples = 0

    with torch.no_grad():
        for i, (pre, post, b, d) in enumerate(loader):
            pre = pre.to(device)
            post = post.to(device)
            b = b.to(device)
            d = d.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(pre, post)

            acc_raw.update(outputs, b, d, threshold=args.threshold)

            # Also evaluate damage masked by the predicted building footprint
            b_pred = (torch.sigmoid(outputs["building"].float()) > args.threshold)
            masked_logits = outputs["damage"].float().clone()
            masked_logits[:, 0:1][~b_pred] = 1e4  # force non-building pixels to bg
            acc_masked.update({"building": outputs["building"], "damage": masked_logits}, b, d, threshold=args.threshold)

            if saved_samples < args.samples:
                pred_mask = masked_logits.argmax(dim=1)[0].detach().cpu().numpy()
                true_mask = d[0].detach().cpu().numpy()
                pre_rgb = _unnormalize(pre[0])
                post_rgb = _unnormalize(post[0])
                save_sample_figure(
                    rows[i], pre_rgb, post_rgb, true_mask, pred_mask,
                    sample_dir / f"{saved_samples + 1:02d}_{rows[i]['id']}.png",
                )
                saved_samples += 1

    raw_metrics = acc_raw.compute()
    masked_metrics = acc_masked.compute()

    result = {
        "split": args.split,
        "num_pairs": len(rows),
        "backbone": backbone,
        "eval_mode": "full_resolution" if eval_crop is None else f"center_crop_{eval_crop}",
        "threshold": args.threshold,
        "localization_f1": raw_metrics["loc_f1"],
        "damage_f1": raw_metrics["damage_f1"],
        "damage_harmonic_mean": raw_metrics["damage_hmean"],
        "xview2_score": raw_metrics["xview2"],
        "masked_by_building_head": {
            "damage_f1": masked_metrics["damage_f1"],
            "damage_harmonic_mean": masked_metrics["damage_hmean"],
            "xview2_score": masked_metrics["xview2"],
        },
        "confusion_matrix": raw_metrics["confusion_matrix"],
        "confusion_matrix_classes": ["background"] + CLASSES,
    }

    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    save_confusion_matrix(np.asarray(raw_metrics["confusion_matrix"], dtype=np.int64), out_dir / "confusion_matrix.png")

    print(json.dumps({k: v for k, v in result.items() if k != "confusion_matrix"}, indent=2))
    print(f"Saved confusion matrix: {out_dir / 'confusion_matrix.png'}")
    print(f"Saved {saved_samples} sample predictions: {sample_dir}")


if __name__ == "__main__":
    main()

"""Training pipeline for xBD building damage assessment (Siamese U-Net).

Features:
- Step 0 safety checks: verifies train pair count and CUDA GPU availability.
- Step 2 stratified 85/15 split by disaster event (saved to outputs/, zero leakage).
- Step 4 two-stage training:
    * 3 short tuning runs (learning rate, damage loss weight, crop size) on val set only
    * 1 full training run with the best settings
- Proper losses: Dice+BCE for binary building head; softmax Dice + weighted CE or Focal
  for the 5-class damage head.
- AdamW with weight decay, differential LR (0.1x encoder), linear warmup + cosine decay.
- AMP mixed precision, gradient clipping, decoder dropout, augmentation, early stopping
  (patience 8) on global dataset-level validation xView2 score.
- Automatic per-epoch overfitting & underfitting checks + curves in outputs/plots/.

STRICT RULE: Never opens, lists, reads, or uses any test directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import (
    CLASSES,
    NUM_DAMAGE_CLASSES,
    XBDPairs,
    compute_class_weights,
    discover_pairs,
    make_split,
    resolve_data_dir,
    summarize_split,
)
from model import SiameseUNet

SEED = 2025


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def binary_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice loss for binary building logits (B, 1, H, W) vs {0, 1} target."""
    probs = torch.sigmoid(logits)
    dims = (0, 2, 3)
    inter = (probs * target).sum(dim=dims)
    denom = probs.sum(dim=dims) + target.sum(dim=dims)
    return 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()


def multiclass_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1.0,
    ignore_bg: bool = False,
) -> torch.Tensor:
    """Soft multi-class Dice loss using SOFTMAX over class dimension."""
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    if ignore_bg:
        probs = probs[:, 1:]
        one_hot = one_hot[:, 1:]
    dims = (0, 2, 3)
    inter = (probs * one_hot).sum(dim=dims)
    denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
    return 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()


def focal_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Multi-class Focal Cross-Entropy loss for severe class imbalance."""
    ce_none = F.cross_entropy(logits, target, weight=weight, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
    return (((1.0 - pt) ** gamma) * ce_none).mean()


def compute_total_loss(
    outputs: Dict[str, torch.Tensor],
    building: torch.Tensor,
    damage: torch.Tensor,
    class_weights: torch.Tensor,
    damage_weight: float = 1.0,
    loss_type: str = "ce",
    focal_gamma: float = 2.0,
) -> Tuple[torch.Tensor, float, float]:
    """Combined building (BCE + Dice) + damage (weighted CE/Focal + softmax Dice) loss."""
    b_loss = F.binary_cross_entropy_with_logits(outputs["building"], building) + binary_dice_loss(
        outputs["building"], building
    )
    if loss_type == "focal":
        d_ce = focal_ce_loss(outputs["damage"], damage, weight=class_weights, gamma=focal_gamma)
    else:
        d_ce = F.cross_entropy(outputs["damage"], damage, weight=class_weights)
    d_dice = multiclass_dice_loss(outputs["damage"], damage, ignore_bg=False)
    d_loss = d_ce + d_dice
    total = b_loss + damage_weight * d_loss
    return total, float(b_loss.detach()), float(d_loss.detach())


class MetricAccumulator:
    """Accumulates global pixel-level TP, FP, FN across an entire split.

    Avoids the per-image F1 bug where images missing a rare class receive F1=1.0.
    """

    def __init__(self, num_classes: int = NUM_DAMAGE_CLASSES) -> None:
        self.num_classes = num_classes
        self.b_tp = 0
        self.b_fp = 0
        self.b_fn = 0
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(
        self,
        outputs: Dict[str, torch.Tensor],
        building: torch.Tensor,
        damage: torch.Tensor,
        threshold: float = 0.5,
    ) -> None:
        b_pred = (torch.sigmoid(outputs["building"]) > threshold).bool()
        b_true = building.bool()
        self.b_tp += int((b_pred & b_true).sum().item())
        self.b_fp += int((b_pred & ~b_true).sum().item())
        self.b_fn += int((~b_pred & b_true).sum().item())

        d_pred = outputs["damage"].argmax(dim=1).detach().cpu().numpy().ravel()
        d_true = damage.detach().cpu().numpy().ravel()
        self.cm += np.bincount(
            d_true * self.num_classes + d_pred, minlength=self.num_classes * self.num_classes
        ).reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, object]:
        loc_f1 = (2.0 * self.b_tp) / max(1, 2 * self.b_tp + self.b_fp + self.b_fn)
        damage_f1: Dict[str, float] = {}
        vals: List[float] = []
        for idx, name in enumerate(CLASSES, start=1):
            tp = int(self.cm[idx, idx])
            fp = int(self.cm[:, idx].sum() - tp)
            fn = int(self.cm[idx, :].sum() - tp)
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            damage_f1[name] = float(f1)
            vals.append(float(f1))

        if all(v > 0 for v in vals):
            hmean = len(vals) / sum(1.0 / v for v in vals)
        else:
            hmean = 0.0
        xview2 = 0.3 * loc_f1 + 0.7 * hmean
        return {
            "loc_f1": float(loc_f1),
            "damage_f1": damage_f1,
            "damage_hmean": float(hmean),
            "xview2": float(xview2),
            "confusion_matrix": self.cm.tolist(),
        }


def build_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup followed by cosine decay down to 1% of peak LR."""
    warmup_steps = max(1, warmup_steps)
    total_steps = max(warmup_steps + 1, total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def diagnose_fit(history: List[Dict[str, object]]) -> str:
    """Plain-English overfitting/underfitting check from train vs val curves."""
    if len(history) < 3:
        return "Too few epochs to diagnose fit reliably."
    first, last = history[0], history[-1]
    best_ep = max(history, key=lambda r: float(r["xview2"]))
    val_losses = [float(r["val_loss"]) for r in history]
    train_losses = [float(r["train_loss"]) for r in history]
    min_vl_idx = int(np.argmin(val_losses))

    if train_losses[-1] > 0.85 * train_losses[0] and float(best_ep["xview2"]) < 0.25:
        return (
            "UNDERFITTING SIGNAL: Both train and validation losses remained high. "
            "Try increasing model capacity (--backbone resnet50 or efficientnet_b0), "
            "epochs, or learning rate."
        )
    if (len(history) - 1 - min_vl_idx >= 3) and (val_losses[-1] > val_losses[min_vl_idx] * 1.05) and (train_losses[-1] < train_losses[min_vl_idx] * 0.95):
        return (
            f"OVERFITTING SIGNAL: Val loss worsened after epoch {min_vl_idx + 1} "
            f"({val_losses[min_vl_idx]:.4f} -> {val_losses[-1]:.4f}) while train loss kept dropping. "
            "Early stopping restored the best checkpoint; if gap grows, raise --dropout or --weight-decay."
        )
    return (
        f"FIT LOOKS HEALTHY: Best val xView2={float(best_ep['xview2']):.4f} at epoch {best_ep['epoch']} "
        f"(train_loss {first['train_loss']:.4f} -> {last['train_loss']:.4f}, "
        f"val_loss {first['val_loss']:.4f} -> {last['val_loss']:.4f})."
    )


def save_training_plots(history: List[Dict[str, object]], plot_dir: Path, prefix: str = "final") -> None:
    """Save loss, xView2/localization F1, per-class damage F1, and LR curves."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    ep = [int(r["epoch"]) for r in history]

    # Loss curves
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ep, [r["train_loss"] for r in history], label="Train loss", linewidth=2)
    ax.plot(ep, [r["val_loss"] for r in history], label="Validation loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Combined loss")
    ax.set_title(f"Training vs Validation Loss ({prefix})")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(plot_dir / f"{prefix}_loss_curves.png", dpi=140)
    plt.close(fig)

    # xView2 & Localization F1
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ep, [r["xview2"] for r in history], label="xView2 score", linewidth=2.2)
    ax.plot(ep, [r["loc_f1"] for r in history], label="Localization F1", linestyle="--")
    ax.plot(ep, [r["damage_hmean"] for r in history], label="Damage Harmonic F1", linestyle=":")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Validation Metrics ({prefix})")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(plot_dir / f"{prefix}_xview2_curves.png", dpi=140)
    plt.close(fig)

    # Per-class damage F1
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in CLASSES:
        ax.plot(ep, [r[f"f1_{name}"] for r in history], label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Per-Class Validation Damage F1 ({prefix})")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(plot_dir / f"{prefix}_damage_f1_curves.png", dpi=140)
    plt.close(fig)

    # Learning rate schedule
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(ep, [r["decoder_lr"] for r in history], label="Decoder LR")
    ax.plot(ep, [r["encoder_lr"] for r in history], label="Encoder LR", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title(f"Learning Rate Schedule ({prefix})")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(plot_dir / f"{prefix}_lr_schedule.png", dpi=140)
    plt.close(fig)


def run_experiment(
    name: str,
    train_rows: List[Dict[str, str]],
    val_rows: List[Dict[str, str]],
    class_weights: torch.Tensor,
    cfg: Dict[str, object],
    device: torch.device,
    out_dir: Path,
    save_best_global: bool = False,
    global_best_score: float = -1.0,
) -> Tuple[float, Dict[str, object], List[Dict[str, object]]]:
    """Train one model configuration and return (best_xview2, best_info, history)."""
    seed_all(SEED)
    amp = device.type == "cuda"
    crop = int(cfg["crop"])
    val_crop = None if cfg.get("val_full_res", True) else crop
    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    lr = float(cfg["lr"])
    enc_mult = float(cfg["encoder_lr_mult"])
    damage_weight = float(cfg["damage_loss_weight"])
    loss_type = str(cfg["loss_type"])
    dropout = float(cfg["dropout"])
    weight_decay = float(cfg["weight_decay"])
    patience = int(cfg["patience"])
    num_workers = int(cfg["num_workers"])
    cache_dir = out_dir / "mask_cache"

    train_ds = XBDPairs(train_rows, crop=crop, augment=True, cache_dir=cache_dir)
    val_ds = XBDPairs(val_rows, crop=val_crop, augment=False, cache_dir=cache_dir)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=amp, drop_last=len(train_ds) > batch_size,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1 if val_crop is None else max(1, batch_size // 2),
        shuffle=False, num_workers=num_workers, pin_memory=amp,
    )

    model = SiameseUNet(backbone=str(cfg["backbone"]), pretrained=True, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder_parameters(), "lr": lr * enc_mult},
            {"params": model.decoder_parameters(), "lr": lr},
        ],
        weight_decay=weight_decay,
    )
    warmup_epochs = min(2, max(1, epochs // 5))
    scheduler = build_scheduler(optimizer, warmup_epochs * len(train_loader), epochs * len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    cw_dev = class_weights.to(device)

    best_score = -1.0
    best_epoch = 0
    best_metrics: Dict[str, object] = {}
    wait = 0
    history: List[Dict[str, object]] = []
    min_val_loss = float("inf")

    print(f"\n--- Run: {name} | backbone={model.encoder_source} | lr={lr} | dw={damage_weight} | crop={crop} | loss={loss_type} | epochs={epochs} ---")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        t_loss_sum = 0.0
        for pre, post, b, d in train_loader:
            pre = pre.to(device, non_blocking=True)
            post = post.to(device, non_blocking=True)
            b = b.to(device, non_blocking=True)
            d = d.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                outputs = model(pre, post)
                loss, _, _ = compute_total_loss(outputs, b, d, cw_dev, damage_weight, loss_type)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            t_loss_sum += float(loss.detach())

        # Full validation pass with global TP/FP/FN accumulation
        model.eval()
        v_loss_sum = 0.0
        acc = MetricAccumulator()
        with torch.no_grad():
            for pre, post, b, d in val_loader:
                pre = pre.to(device, non_blocking=True)
                post = post.to(device, non_blocking=True)
                b = b.to(device, non_blocking=True)
                d = d.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    outputs = model(pre, post)
                    v_loss, _, _ = compute_total_loss(outputs, b, d, cw_dev, damage_weight, loss_type)
                v_loss_sum += float(v_loss.detach())
                acc.update(outputs, b, d)

        metrics = acc.compute()
        train_loss = t_loss_sum / max(1, len(train_loader))
        val_loss = v_loss_sum / max(1, len(val_loader))
        min_val_loss = min(min_val_loss, val_loss)
        row: Dict[str, object] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "loc_f1": round(float(metrics["loc_f1"]), 5),
            "damage_hmean": round(float(metrics["damage_hmean"]), 5),
            "xview2": round(float(metrics["xview2"]), 5),
            "encoder_lr": optimizer.param_groups[0]["lr"],
            "decoder_lr": optimizer.param_groups[1]["lr"],
            "seconds": round(time.time() - t0, 1),
        }
        for cname in CLASSES:
            row[f"f1_{cname}"] = round(float(metrics["damage_f1"][cname]), 5)
        history.append(row)

        flag = ""
        if epoch >= 4 and val_loss > min_val_loss * 1.08 and train_loss < history[-2]["train_loss"]:
            flag = " [WARN: val loss rising]"
        print(
            f"[{name}] ep {epoch:02d}/{epochs:02d} ({row['seconds']}s) | "
            f"train={train_loss:.4f} val={val_loss:.4f} | "
            f"loc={row['loc_f1']:.4f} hmean={row['damage_hmean']:.4f} xView2={row['xview2']:.4f}{flag}"
        )

        if float(metrics["xview2"]) > best_score:
            best_score = float(metrics["xview2"])
            best_epoch = epoch
            best_metrics = metrics
            wait = 0
            if save_best_global and best_score >= global_best_score:
                global_best_score = best_score
                ckpt_settings = dict(cfg)
                ckpt_settings.update(
                    {
                        "run_name": name,
                        "best_epoch": best_epoch,
                        "best_val_xview2": best_score,
                        "best_val_loc_f1": float(metrics["loc_f1"]),
                        "best_val_damage_f1": metrics["damage_f1"],
                        "class_weights": class_weights.tolist(),
                        "encoder_source": model.encoder_source,
                        "pairs_train": len(train_rows),
                        "pairs_val": len(val_rows),
                        "seed": SEED,
                        "device": str(device),
                    }
                )
                torch.save({"model": model.state_dict(), "settings": ckpt_settings}, out_dir / "best_model.pth")
                (out_dir / "config.json").write_text(json.dumps(ckpt_settings, indent=2), encoding="utf-8")
        else:
            wait += 1
            if wait >= patience:
                print(f"[{name}] Early stopping triggered (patience={patience}). Best epoch={best_epoch}, xView2={best_score:.4f}")
                break

    # Save CSV history and plots
    with (out_dir / f"history_{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    save_training_plots(history, out_dir / "plots", prefix=name)

    print(f"[{name}] {diagnose_fit(history)}")
    return best_score, {"epoch": best_epoch, "metrics": best_metrics, "settings": cfg}, history


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Siamese U-Net on xBD (train split only).")
    ap.add_argument("--data-dir", default=None, help="Path to xBD train dir (default: the user's Downloads training folder)")
    ap.add_argument("--out-dir", default="outputs", help="Output directory for checkpoints, splits, plots")
    ap.add_argument("--backbone", default="resnet34", choices=["resnet34", "resnet50", "efficientnet_b0"])
    ap.add_argument("--loss", default="ce", choices=["ce", "focal"], help="Damage classification loss")
    ap.add_argument("--epochs", type=int, default=50, help="Epochs for the final full training run")
    ap.add_argument("--tune-epochs", type=int, default=8, help="Epochs for each short tuning run")
    ap.add_argument("--runs", type=int, default=3, help="Number of short tuning runs (0 to skip)")
    ap.add_argument("--crop", type=int, default=512, help="Training random crop size")
    ap.add_argument("--batch", type=int, default=4, help="Training batch size")
    ap.add_argument("--lr", type=float, default=1e-4, help="Decoder learning rate (when --runs 0)")
    ap.add_argument("--damage-weight", type=float, default=1.0, help="Weight on damage loss (when --runs 0)")
    ap.add_argument("--dropout", type=float, default=0.2, help="Decoder spatial dropout")
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    ap.add_argument("--patience", type=int, default=8, help="Early stopping patience")
    ap.add_argument("--workers", type=int, default=-1, help="DataLoader workers (-1 = auto)")
    ap.add_argument("--val-crop", type=int, default=0, help="0 = full 1024x1024 validation (recommended)")
    ap.add_argument("--allow-cpu", action="store_true", help="Explicitly allow CPU training (slow)")
    ap.add_argument("--allow-small-dataset", action="store_true", help="Proceed even if <2000 train pairs")
    args = ap.parse_args()

    train_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    seed_all(SEED)

    # Step 0: Hardware check
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"CUDA GPU detected: {gpu_name} ({vram_gb:.2f} GB VRAM)")
        device = torch.device("cuda")
    else:
        print("NO CUDA GPU DETECTED on this machine.")
        if not args.allow_cpu:
            print("Stopping per instructions instead of running a tiny CPU model.")
            print("Please upload and run xbd_damage_assessment_kaggle.ipynb on Kaggle's free GPU.")
            return
        device = torch.device("cpu")

    # Step 0: Data check
    rows = discover_pairs(train_dir)
    print(f"Found {len(rows)} complete pre/post pairs with post labels in {train_dir}")
    if len(rows) < 2000 and not args.allow_small_dataset:
        print(f"STOPPING: Found only {len(rows)} complete pairs (expected ~2,799). Fix extraction first.")
        return

    # Step 2: Stratified 85/15 split
    split_train_path = out_dir / "train_split.json"
    split_val_path = out_dir / "val_split.json"
    if split_train_path.is_file() and split_val_path.is_file():
        train_rows = json.loads(split_train_path.read_text(encoding="utf-8"))
        val_rows = json.loads(split_val_path.read_text(encoding="utf-8"))
        if len(train_rows) + len(val_rows) != len(rows):
            print("Saved split size differs from current dataset; rebuilding stratified split.")
            train_rows, val_rows = make_split(rows, seed=SEED, train_fraction=0.85)
            split_train_path.write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
            split_val_path.write_text(json.dumps(val_rows, indent=2), encoding="utf-8")
        else:
            print("Reusing saved split lists.")
    else:
        train_rows, val_rows = make_split(rows, seed=SEED, train_fraction=0.85)
        split_train_path.write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
        split_val_path.write_text(json.dumps(val_rows, indent=2), encoding="utf-8")

    assert not ({r["id"] for r in train_rows} & {r["id"] for r in val_rows}), "Train/val overlap detected!"
    print(f"Split -> train: {len(train_rows)} pairs | val: {len(val_rows)} pairs (overlap: 0)")
    if len(val_rows) < 200:
        print(f"WARNING: Validation set has {len(val_rows)} pairs (< 200 target).")
    for ev, cnt in summarize_split(train_rows, val_rows).items():
        print(f"  {ev:24s}: train={cnt['train']:4d} | val={cnt['val']:4d}")

    # Class weights from training masks ONLY
    print("Computing damage class weights from training masks only...")
    class_weights = compute_class_weights(train_rows)
    print("Class weights [bg, no, minor, major, destroyed]:", [round(float(x), 3) for x in class_weights.tolist()])

    num_workers = args.workers if args.workers >= 0 else (2 if has_cuda and os.name != "nt" else 0)
    base_cfg = {
        "backbone": args.backbone,
        "loss_type": args.loss,
        "encoder_lr_mult": 0.1,
        "batch_size": args.batch,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "num_workers": num_workers,
        "val_full_res": args.val_crop <= 0,
    }

    # Stage A: Short tuning runs (judged on validation set only)
    tuning_results: List[Dict[str, object]] = []
    if args.runs > 0:
        candidates = [
            {"lr": 1e-4, "damage_loss_weight": 1.0, "crop": args.crop},
            {"lr": 2e-4, "damage_loss_weight": 1.0, "crop": args.crop},
            {"lr": 1e-4, "damage_loss_weight": 1.5, "crop": max(256, min(args.crop, 384))},
        ][: min(args.runs, 3)]

        for idx, cand in enumerate(candidates, start=1):
            t_cfg = dict(base_cfg)
            t_cfg.update(cand)
            t_cfg["epochs"] = args.tune_epochs
            score, info, _ = run_experiment(
                f"tune_{idx}", train_rows, val_rows, class_weights, t_cfg, device, out_dir,
                save_best_global=False,
            )
            tuning_results.append({"run": f"tune_{idx}", "val_xview2": score, "params": cand, "best_epoch": info["epoch"]})

        (out_dir / "tuning_results.json").write_text(json.dumps(tuning_results, indent=2), encoding="utf-8")
        best_tune = max(tuning_results, key=lambda r: float(r["val_xview2"]))
        best_params = dict(best_tune["params"])
        print(f"\nBest tuning run: {best_tune['run']} (val xView2={best_tune['val_xview2']:.4f}) -> {best_params}")
    else:
        best_params = {"lr": args.lr, "damage_loss_weight": args.damage_weight, "crop": args.crop}

    # Stage B: Full training run with best settings
    final_cfg = dict(base_cfg)
    final_cfg.update(best_params)
    final_cfg["epochs"] = args.epochs
    final_score, final_info, _ = run_experiment(
        "final", train_rows, val_rows, class_weights, final_cfg, device, out_dir,
        save_best_global=True, global_best_score=-1.0,
    )
    print(f"\n=== TRAINING COMPLETE ===")
    print(f"Best validation xView2: {final_score:.4f} (epoch {final_info['epoch']})")
    print(f"Saved best checkpoint:  {out_dir / 'best_model.pth'}")
    print(f"Saved final config:     {out_dir / 'config.json'}")


if __name__ == "__main__":
    main()

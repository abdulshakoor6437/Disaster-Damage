"""Step 1: Training-only Exploratory Data Analysis (EDA) for xBD.

STRICT RULE: This script only inspects the training directory (default: the user's Downloads training folder).
It never opens, lists, or reads anything in the test directory.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from dataset import CLASSES, colorize_damage, parse_polygons, rasterize, resolve_data_dir

_PAIR_RE = re.compile(r"^(.+_\d+)_(pre|post)_disaster$")


def polygon_area(pts: List[Tuple[float, float]]) -> float:
    """Shoelace formula for polygon area in pixel^2."""
    n = len(pts)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


def save_sample_previews(
    complete_pairs: Dict[str, Dict[str, Path]],
    lbl_dir: Path,
    out_dir: Path,
    num_samples: int = 6,
) -> int:
    """Save side-by-side pre/post/mask previews and individual PNGs to outputs/eda."""
    saved = 0
    for scene_id in sorted(complete_pairs.keys()):
        if saved >= num_samples:
            break
        label_path = lbl_dir / f"{scene_id}_post_disaster.json"
        if not label_path.is_file():
            continue

        pre_img = np.array(Image.open(complete_pairs[scene_id]["pre"]).convert("RGB"))
        post_img = np.array(Image.open(complete_pairs[scene_id]["post"]).convert("RGB"))
        _, damage_mask = rasterize(label_path, size=pre_img.shape[:2])
        mask_rgb = colorize_damage(damage_mask)

        saved += 1
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(pre_img)
        axes[0].set_title(f"Pre-disaster\n{scene_id}")
        axes[1].imshow(post_img)
        axes[1].set_title("Post-disaster")
        axes[2].imshow(mask_rgb)
        axes[2].set_title("Damage Mask (G=no, Y=min, O=maj, R=dest)")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(out_dir / f"sample_{saved}_{scene_id}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        # Also save individual PNGs for inspection
        Image.fromarray(pre_img).save(out_dir / f"sample_{saved}_pre.png")
        Image.fromarray(post_img).save(out_dir / f"sample_{saved}_post.png")
        Image.fromarray(mask_rgb).save(out_dir / f"sample_{saved}_mask.png")
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze the xBD training dataset only.")
    ap.add_argument("--data-dir", default=None, help="Path to xBD train directory (default: the user's Downloads training folder)")
    ap.add_argument("--out-dir", default="outputs/eda", help="Directory for EDA plots and summaries")
    ap.add_argument("--samples", type=int, default=6, help="Number of pre/post/mask previews to save")
    args = ap.parse_args()

    train_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_dir = train_dir / "images"
    lbl_dir = train_dir / "labels"
    tgt_dir = train_dir / "targets"

    print("=== STEP 1: TRAINING DATA ANALYSIS ===")
    print(f"Train directory: {train_dir}")
    print("Subfolders present:", [p.name for p in sorted(train_dir.iterdir()) if p.is_dir()])
    print("Naming pattern: {disaster}_{zero-padded-id}_{pre|post}_disaster.{png|json}")

    png_files = sorted(img_dir.glob("*.png")) if img_dir.is_dir() else []
    json_files = sorted(lbl_dir.glob("*.json")) if lbl_dir.is_dir() else []
    tgt_files = sorted(tgt_dir.glob("*.png")) if tgt_dir.is_dir() else []
    print(f"Counts -> images/*.png: {len(png_files)}, labels/*.json: {len(json_files)}, targets/*.png: {len(tgt_files)}")

    # Group images into pre/post pairs
    img_groups: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for p in png_files:
        m = _PAIR_RE.match(p.stem)
        if m:
            img_groups[m.group(1)][m.group(2)] = p
    complete_pairs = {k: v for k, v in img_groups.items() if set(v.keys()) == {"pre", "post"}}

    # Also check label-only pair count so incomplete image extraction is immediately clear
    lbl_groups: Dict[str, set[str]] = defaultdict(set)
    for p in json_files:
        m = _PAIR_RE.match(p.stem)
        if m:
            lbl_groups[m.group(1)].add(m.group(2))
    complete_label_pairs = {k for k, v in lbl_groups.items() if v == {"pre", "post"}}

    events_img = Counter(k.rsplit("_", 1)[0] for k in complete_pairs)
    events_lbl = Counter(k.rsplit("_", 1)[0] for k in complete_label_pairs)

    print(f"Complete pre/post image pairs: {len(complete_pairs)} (expected ~2,799)")
    print(f"Complete pre/post label pairs: {len(complete_label_pairs)}")
    if len(complete_pairs) < 2000:
        print("WARNING: Image pair count is far below ~2,799! Extraction appears incomplete.")

    print("\nPairs per disaster event (images vs labels):")
    for ev in sorted(set(events_img) | set(events_lbl)):
        print(f"  {ev:24s}: images={events_img[ev]:4d} | labels={events_lbl[ev]:4d}")

    # Check sample image resolutions
    sizes = Counter()
    for p in png_files[:100]:
        with Image.open(p) as im:
            sizes[im.size] += 1
    if sizes:
        print("\nSample image dimensions (first 100 PNGs):", dict(sizes))

    # Parse all post-disaster label JSONs for building counts and sizes
    counts = Counter()
    areas: List[float] = []
    post_jsons = sorted(lbl_dir.glob("*_post_disaster.json")) if lbl_dir.is_dir() else []
    for jp in post_jsons:
        items, _, _ = parse_polygons(jp)
        for subtype, pts in items:
            counts[subtype] += 1
            areas.append(polygon_area(pts))

    total_all = sum(counts.values())
    total_4 = sum(counts[c] for c in CLASSES)
    print(f"\nParsed {len(post_jsons)} post-disaster JSONs -> {total_all:,} total building polygons")
    print("Damage class counts (4 graded classes only):")
    for c in CLASSES:
        n = counts[c]
        pct = 100.0 * n / max(1, total_4)
        print(f"  {c:14s}: {n:7,} ({pct:6.2f}%)")
    for c in sorted(counts):
        if c not in CLASSES:
            print(f"  {c:14s}: {counts[c]:7,} (excluded from 4 damage classes)")

    area_stats: Dict[str, float] = {}
    if areas:
        arr = np.asarray(areas, dtype=np.float64)
        for name, q in [("min", 0), ("p1", 1), ("p5", 5), ("p10", 10), ("p25", 25),
                        ("median", 50), ("p75", 75), ("p90", 90), ("p95", 95), ("p99", 99), ("max", 100)]:
            area_stats[name] = round(float(np.percentile(arr, q)), 2)
        area_stats["mean"] = round(float(arr.mean()), 2)
        print("\nBuilding polygon area (pixels^2):", area_stats)

        # Save class distribution plot
        fig, ax = plt.subplots(figsize=(7, 4))
        vals = [counts[c] for c in CLASSES]
        colors = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
        bars = ax.bar(CLASSES, vals, color=colors)
        ax.set_ylabel("Building count")
        ax.set_title("xBD Training Damage Class Distribution")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}\n({100*v/max(1,total_4):.1f}%)",
                    ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        fig.savefig(out_dir / "class_distribution.png", dpi=130)
        plt.close(fig)

        # Save polygon area histogram (log scale)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(np.clip(arr, 1, None), bins=np.logspace(0, 6, 50), color="#3498db", edgecolor="white")
        ax.set_xscale("log")
        ax.set_xlabel("Building polygon area (pixels^2, log scale)")
        ax.set_ylabel("Count")
        ax.set_title(f"Building Size Distribution (median={area_stats['median']:.0f} px^2)")
        plt.tight_layout()
        fig.savefig(out_dir / "area_histogram.png", dpi=130)
        plt.close(fig)

    saved = save_sample_previews(complete_pairs, lbl_dir, out_dir, num_samples=args.samples)
    print(f"\nSaved {saved} sample pre/post/mask previews to {out_dir}")

    summary = {
        "train_dir": str(train_dir),
        "images_png": len(png_files),
        "labels_json": len(json_files),
        "targets_png": len(tgt_files),
        "complete_image_pairs": len(complete_pairs),
        "complete_label_pairs": len(complete_label_pairs),
        "pairs_per_event_images": dict(sorted(events_img.items())),
        "pairs_per_event_labels": dict(sorted(events_lbl.items())),
        "building_counts_all": dict(sorted(counts.items())),
        "damage_class_pct_4way": {c: round(100.0 * counts[c] / max(1, total_4), 2) for c in CLASSES},
        "polygon_area_px2": area_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nHow these findings affect training choices:")
    print("- Severe class imbalance (no-damage dominates) -> use class-weighted CE or Focal + softmax Dice loss.")
    print("- Small building footprints -> keep high-resolution 512x512 crops, U-Net skips, and full 1024x1024 validation.")
    print("- Uneven disaster event sizes -> stratify train/val split by disaster event with a fixed seed.")
    print("- Rare classes make per-image F1 misleading -> compute global dataset-level TP/FP/FN xView2 score.")


if __name__ == "__main__":
    main()

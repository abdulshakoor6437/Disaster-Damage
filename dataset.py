"""xBD paired dataset discovery, event-stratified split, and PyTorch Dataset.

STRICT RULE: This module only operates on the directory explicitly passed to it
(defaulting to the user's Downloads training folder via XBD_TRAIN_DIR). It never accesses any test folder.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Default training data location (override with --data-dir or XBD_TRAIN_DIR env var)
DEFAULT_TRAIN_DIR = Path(
    os.environ.get(
        "XBD_TRAIN_DIR",
        str(Path.home() / "Downloads" / "train_images_labels_targets" / "train"),
    )
)

# Four xBD damage classes (class 0 is reserved for background)
CLASSES: List[str] = ["no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_TO_ID: Dict[str, int] = {name: idx + 1 for idx, name in enumerate(CLASSES)}
NUM_DAMAGE_CLASSES: int = len(CLASSES) + 1  # 5 total (bg + 4 damage levels)

# RGB palette for clear visual masks: bg, no-damage, minor, major, destroyed
DAMAGE_PALETTE: np.ndarray = np.array(
    [
        [15, 15, 20],     # 0: background (near black)
        [46, 204, 113],   # 1: no-damage (green)
        [241, 196, 15],   # 2: minor-damage (yellow)
        [230, 126, 34],   # 3: major-damage (orange)
        [231, 76, 60],    # 4: destroyed (red)
    ],
    dtype=np.uint8,
)

# ImageNet normalization constants for pretrained encoders
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_PAIR_RE = re.compile(r"^(.+_\d+)_(pre|post)_disaster$")
_COORD_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")


def resolve_data_dir(data_dir: Optional[str | Path] = None) -> Path:
    """Resolve the training directory from CLI arg, env var, or default."""
    return Path(data_dir) if data_dir is not None else DEFAULT_TRAIN_DIR


def discover_pairs(root: str | Path) -> List[Dict[str, str]]:
    """Discover complete pre/post image pairs that have a matching post label JSON."""
    root = Path(root)
    img_dir = root / "images"
    lbl_dir = root / "labels"

    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {img_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Missing labels directory: {lbl_dir}")

    found: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for img_path in img_dir.glob("*.png"):
        match = _PAIR_RE.match(img_path.stem)
        if match:
            scene_id, phase = match.group(1), match.group(2)
            found[scene_id][phase] = img_path

    rows: List[Dict[str, str]] = []
    for scene_id, phases in sorted(found.items()):
        if set(phases.keys()) != {"pre", "post"}:
            continue
        post_label = lbl_dir / f"{scene_id}_post_disaster.json"
        if not post_label.is_file():
            continue
        rows.append(
            {
                "id": scene_id,
                "event": scene_id.rsplit("_", 1)[0],
                "pre": str(phases["pre"]),
                "post": str(phases["post"]),
                "label": str(post_label),
            }
        )
    return rows


def make_split(
    rows: List[Dict[str, str]],
    seed: int = 2025,
    train_fraction: float = 0.85,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Stratified split by disaster event with a fixed seed and zero overlap.

    Events with only 1 pair stay in training to preserve event coverage.
    """
    rng = random.Random(seed)
    by_event: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_event[row["event"]].append(row)

    train_rows: List[Dict[str, str]] = []
    val_rows: List[Dict[str, str]] = []

    for event in sorted(by_event.keys()):
        group = list(by_event[event])
        rng.shuffle(group)
        if len(group) > 1:
            n_val = max(1, round(len(group) * (1.0 - train_fraction)))
            n_val = min(n_val, len(group) - 1)  # keep at least 1 sample in train
        else:
            n_val = 0
        val_rows.extend(group[:n_val])
        train_rows.extend(group[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Guarantee zero pair overlap
    train_ids = {r["id"] for r in train_rows}
    val_ids = {r["id"] for r in val_rows}
    overlap = train_ids & val_ids
    assert not overlap, f"Split leakage detected: {len(overlap)} overlapping pairs"
    return train_rows, val_rows


def summarize_split(train_rows: List[Dict[str, str]], val_rows: List[Dict[str, str]]) -> Dict[str, Dict[str, int]]:
    """Return per-event train/val counts for logging."""
    t_cnt = Counter(r["event"] for r in train_rows)
    v_cnt = Counter(r["event"] for r in val_rows)
    events = sorted(set(t_cnt) | set(v_cnt))
    return {ev: {"train": t_cnt[ev], "val": v_cnt[ev]} for ev in events}


def parse_polygons(label_path: str | Path) -> Tuple[List[Tuple[str, List[Tuple[float, float]]]], int, int]:
    """Parse building polygons (pixel coordinates) from an xBD JSON label file."""
    data = json.loads(Path(label_path).read_text(encoding="utf-8"))
    meta = data.get("metadata", {}) or {}
    width = int(meta.get("width", 1024) or 1024)
    height = int(meta.get("height", 1024) or 1024)

    items: List[Tuple[str, List[Tuple[float, float]]]] = []
    for feat in data.get("features", {}).get("xy", []):
        props = feat.get("properties", {}) or {}
        if props.get("feature_type") != "building":
            continue
        wkt = feat.get("wkt", "") or ""
        pts = [(float(x), float(y)) for x, y in _COORD_RE.findall(wkt)]
        if len(pts) >= 3:
            subtype = props.get("subtype") or "un-classified"
            items.append((subtype, pts))
    return items, height, width


def rasterize(
    label_path: str | Path,
    size: Optional[Tuple[int, int]] = None,
    include_unclassified_in_building: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize an xBD post-disaster JSON into:
      - building_mask: uint8 (H, W) with {0, 1}
      - damage_mask:   uint8 (H, W) with {0=bg, 1=no-damage, 2=minor, 3=major, 4=destroyed}

    Un-classified buildings are included in building_mask when requested, and mapped
    to ignore/bg (0) in damage_mask unless excluded via ignore_index.
    """
    items, h, w = parse_polygons(label_path)
    if size is not None:
        h, w = size
    building = np.zeros((h, w), dtype=np.uint8)
    damage = np.zeros((h, w), dtype=np.uint8)

    for subtype, pts in items:
        poly = np.asarray([(round(x), round(y)) for x, y in pts], dtype=np.int32)
        cls_id = CLASS_TO_ID.get(subtype)
        if cls_id is not None:
            cv2.fillPoly(building, [poly], 1)
            cv2.fillPoly(damage, [poly], int(cls_id))
        elif include_unclassified_in_building:
            cv2.fillPoly(building, [poly], 1)
    return building, damage


def colorize_damage(damage_mask: np.ndarray) -> np.ndarray:
    """Map an integer damage mask (H, W) in [0..4] to an RGB visualization (H, W, 3)."""
    clipped = np.clip(damage_mask, 0, len(DAMAGE_PALETTE) - 1)
    return DAMAGE_PALETTE[clipped]


def _load_rgb(path: str) -> np.ndarray:
    """Load an image file as RGB uint8, raising a clear error if unreadable."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class XBDPairs(Dataset):
    """Dataset returning (pre_tensor, post_tensor, building_target, damage_target).

    - When augment=True: random crop + synchronized flips/90-deg rotations + small
      brightness/contrast jitter.
    - When augment=False and crop is None (or <= 0): returns the full image (1024x1024),
      which should be used for validation and final evaluation.
    """

    def __init__(
        self,
        rows: List[Dict[str, str]],
        crop: Optional[int] = 512,
        augment: bool = False,
        cache_dir: Optional[str | Path] = None,
        same_color_jitter: bool = True,
    ) -> None:
        self.rows = rows
        self.crop = crop
        self.augment = augment
        self.same_color_jitter = same_color_jitter
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.rows)

    def _get_masks(self, row: Dict[str, str], h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.cache_dir is not None:
            b_path = self.cache_dir / f"{row['id']}_b.png"
            d_path = self.cache_dir / f"{row['id']}_d.png"
            if b_path.is_file() and d_path.is_file():
                b = cv2.imread(str(b_path), cv2.IMREAD_GRAYSCALE)
                d = cv2.imread(str(d_path), cv2.IMREAD_GRAYSCALE)
                if b is not None and d is not None and b.shape == (h, w):
                    return b, d
            b, d = rasterize(row["label"], size=(h, w))
            cv2.imwrite(str(b_path), b)
            cv2.imwrite(str(d_path), d)
            return b, d
        return rasterize(row["label"], size=(h, w))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        pre = _load_rgb(row["pre"])
        post = _load_rgb(row["post"])
        h, w = pre.shape[:2]
        if post.shape[:2] != (h, w):
            post = cv2.resize(post, (w, h), interpolation=cv2.INTER_LINEAR)

        building, damage = self._get_masks(row, h, w)

        # Random crop for training, optional center crop or full-res for validation
        if self.crop is not None and self.crop > 0:
            c = min(self.crop, h, w)
            if self.augment:
                top = random.randint(0, h - c)
                left = random.randint(0, w - c)
            else:
                top = (h - c) // 2
                left = (w - c) // 2
            pre = pre[top : top + c, left : left + c]
            post = post[top : top + c, left : left + c]
            building = building[top : top + c, left : left + c]
            damage = damage[top : top + c, left : left + c]

        # Synchronized geometric and photometric augmentations
        if self.augment:
            if random.random() < 0.5:
                pre = np.flip(pre, axis=1)
                post = np.flip(post, axis=1)
                building = np.flip(building, axis=1)
                damage = np.flip(damage, axis=1)
            if random.random() < 0.5:
                pre = np.flip(pre, axis=0)
                post = np.flip(post, axis=0)
                building = np.flip(building, axis=0)
                damage = np.flip(damage, axis=0)
            k = random.randint(0, 3)
            if k > 0:
                pre = np.rot90(pre, k)
                post = np.rot90(post, k)
                building = np.rot90(building, k)
                damage = np.rot90(damage, k)
            if random.random() < 0.5:
                alpha1 = random.uniform(0.90, 1.10)
                beta1 = random.uniform(-10.0, 10.0)
                pre = np.clip(pre.astype(np.float32) * alpha1 + beta1, 0, 255).astype(np.uint8)
                if self.same_color_jitter:
                    alpha2, beta2 = alpha1, beta1
                else:
                    alpha2 = random.uniform(0.90, 1.10)
                    beta2 = random.uniform(-10.0, 10.0)
                post = np.clip(post.astype(np.float32) * alpha2 + beta2, 0, 255).astype(np.uint8)

        # Normalize to ImageNet stats and make contiguous CHW tensors
        pre_f = (pre.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        post_f = (post.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

        pre_t = torch.from_numpy(np.ascontiguousarray(pre_f.transpose(2, 0, 1)))
        post_t = torch.from_numpy(np.ascontiguousarray(post_f.transpose(2, 0, 1)))
        b_t = torch.from_numpy(np.ascontiguousarray(building[None, :, :].astype(np.float32)))  # (1, H, W)
        d_t = torch.from_numpy(np.ascontiguousarray(damage.astype(np.int64)))                   # (H, W)
        return pre_t, post_t, b_t, d_t


def compute_class_weights(
    train_rows: List[Dict[str, str]],
    bg_weight: float = 0.25,
    max_weight: float = 8.0,
) -> torch.Tensor:
    """Compute damage class weights strictly from training masks using inverse-sqrt frequency."""
    freq = np.zeros(NUM_DAMAGE_CLASSES, dtype=np.float64)
    for row in train_rows:
        _, damage = rasterize(row["label"])
        freq += np.bincount(damage.ravel(), minlength=NUM_DAMAGE_CLASSES)

    fg_freq = np.maximum(freq[1:], 1.0)
    fg_weights = np.sqrt(fg_freq.sum() / fg_freq)
    fg_weights = fg_weights / fg_weights.mean()
    fg_weights = np.clip(fg_weights, 0.25, max_weight)

    weights = np.concatenate([[bg_weight], fg_weights]).astype(np.float32)
    return torch.from_numpy(weights)

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Chainer 7 predates NumPy 2's np.sctypes removal.
if not hasattr(np, 'sctypes'):
    np.sctypes = {
        'int': [np.int8, np.int16, np.int32, np.int64],
        'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
        'float': [np.float16, np.float32, np.float64],
        'complex': [np.complex64, np.complex128],
        'others': [np.bool_, np.object_, np.bytes_, np.str_, np.void],
    }

import chainer
import chainer.functions as F
from chainer import Variable, optimizers, serializers
from xview2_unet import UNet

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('XBD_TRAIN_DIR', ROOT / 'train'))
TRAIN_LIST = ROOT / 'outputs' / 'train_split.json'
VAL_LIST = ROOT / 'outputs' / 'val_split.json'
BASE_WEIGHTS = ROOT / 'detector_weights' / 'xview2_localization.h5'
OUT_WEIGHTS = ROOT / 'detector_weights' / 'xview2_localization_fulltrain_v3.npz'
MEAN = np.load(ROOT / 'detector_weights' / 'xview2_mean.npy')
SEED = 2026
PATCH = 128
BATCH = 4
LR = 2e-6

if OUT_WEIGHTS.exists():
    raise FileExistsError(f'Refusing to overwrite {OUT_WEIGHTS}')
train_rows = json.loads(TRAIN_LIST.read_text(encoding='utf-8'))
val_rows = json.loads(VAL_LIST.read_text(encoding='utf-8'))
val_ids = {row['id'] for row in val_rows}
by_event: dict[str, list[dict]] = defaultdict(list)
for row in train_rows:
    pre_path = Path(row['pre'])
    post_path = Path(row['post'])
    label_path = Path(row['label'])
    inside_training_root = all(path.resolve().is_relative_to(DATA_ROOT.resolve()) for path in (pre_path, post_path, label_path))
    if row['id'] not in val_ids and inside_training_root and pre_path.is_file() and post_path.is_file() and label_path.is_file():
        by_event[row['event']].append(row)
selected = []
for event in sorted(by_event):
    selected.extend(sorted(by_event[event], key=lambda row: row['id']))
if len(selected) < 2000:
    raise RuntimeError(f'Expected the full training split under {DATA_ROOT}; found only {len(selected)} complete scenes')
rng = np.random.default_rng(SEED)

coord_re = re.compile(r'(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)')
def load_training_crop(row: dict) -> tuple[np.ndarray, np.ndarray] | None:
    image = np.asarray(Image.open(row['pre']).convert('RGB'))
    label_path = Path(row['label']).with_name(row['id'] + '_pre_disaster.json')
    payload = json.loads(label_path.read_text(encoding='utf-8'))
    valid = []
    mask = np.zeros(image.shape[:2], dtype=np.int32)
    for feature in payload.get('features', {}).get('xy', []):
        wkt = feature.get('wkt') if isinstance(feature, dict) else None
        if not isinstance(wkt, str):
            continue
        points = [(float(x), float(y)) for x, y in coord_re.findall(wkt)]
        if len(points) < 3:
            continue
        polygon = np.rint(points).astype(np.int32)
        cv2.fillPoly(mask, [polygon], 1)
        xs, ys = zip(*points)
        valid.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))
    if not valid:
        return None
    cx, cy = valid[int(rng.integers(0, len(valid)))]
    left = min(max(int(round(cx - PATCH / 2)), 0), image.shape[1] - PATCH)
    top = min(max(int(round(cy - PATCH / 2)), 0), image.shape[0] - PATCH)
    image = image[top:top + PATCH, left:left + PATCH]
    target = mask[top:top + PATCH, left:left + PATCH]
    if rng.random() < 0.5:
        image, target = image[:, ::-1], target[:, ::-1]
    if rng.random() < 0.5:
        image, target = image[::-1], target[::-1]
    image = (image.astype(np.float32) - MEAN[None, None, :]) / 255.0
    return np.ascontiguousarray(image.transpose(2, 0, 1)), np.ascontiguousarray(target.astype(np.int32))

model = UNet()
serializers.load_npz(str(BASE_WEIGHTS), model)
optimizer = optimizers.Adam(alpha=LR)
optimizer.setup(model)
start = time.perf_counter()
losses = []
updates = 0
used_scenes = 0
for batch_start in range(0, len(selected), BATCH):
    rows = selected[batch_start:batch_start + BATCH]
    prepared = [(row, sample) for row in rows if (sample := load_training_crop(row)) is not None]
    samples = [sample for _, sample in prepared]
    if not samples:
        continue
    used_scenes += len(prepared)
    x = np.stack([sample[0] for sample in samples]).astype(np.float32)
    y = np.stack([sample[1] for sample in samples]).astype(np.int32)
    model.cleargrads()
    with chainer.using_config('device', -1), chainer.using_config('train', True):
        loss = F.softmax_cross_entropy(model.forward(Variable(x)), y)
    loss.backward()
    optimizer.update()
    losses.append(float(loss.array))
    updates += 1
    if updates % 10 == 0 or updates == 1:
        print(f'update {updates}/{(len(selected)+BATCH-1)//BATCH} loss={losses[-1]:.5f}', flush=True)

serializers.save_npz(str(OUT_WEIGHTS), model)
summary = {
    'base_checkpoint': str(BASE_WEIGHTS.name),
    'fine_tuned_checkpoint': str(OUT_WEIGHTS.name),
    'training_split': str(TRAIN_LIST.relative_to(ROOT)),
    'validation_split_excluded_from_training': str(VAL_LIST.relative_to(ROOT)),
    'training_data_root': str(DATA_ROOT),
    'selected_scenes': len(selected),
    'training_scenes': used_scenes,
    'skipped_empty_scenes': len(selected) - used_scenes,
    'events': sorted({row['event'] for row in selected}),
    'patch_size': PATCH,
    'batch_size': BATCH,
    'updates': updates,
    'learning_rate': LR,
    'seed': SEED,
    'loss_first': losses[0],
    'loss_last': losses[-1],
    'elapsed_seconds': round(time.perf_counter() - start, 2),
}
(ROOT / 'detector_weights' / 'xview2_localization_finetune_full.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2), flush=True)

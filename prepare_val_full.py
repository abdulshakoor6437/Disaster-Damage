import os, re, json, glob, random
import numpy as np
from PIL import Image
from collections import defaultdict

DATA = os.environ.get("XBD_TRAIN_DIR", r"C:\xbd\train")
SIZE = 64
SEED = 2025
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
random.seed(SEED)

def get_box(wkt):
    pts = re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", wkt)
    xs = [float(a) for a, b in pts]
    ys = [float(b) for a, b in pts]
    return min(xs), min(ys), max(xs), max(ys)

records = []
for f in sorted(glob.glob(os.path.join(DATA, "labels", "*_post_disaster.json"))):
    scene = os.path.basename(f).replace("_post_disaster.json", "")
    d = json.load(open(f))
    for feat in d["features"]["xy"]:
        sub = feat["properties"].get("subtype")
        if sub in CLASSES:
            records.append((scene, CLASSES.index(sub), get_box(feat["wkt"])))

by_event = defaultdict(list)
for s in sorted({r[0] for r in records}):
    by_event[s.split("_")[0]].append(s)
val_scenes = set()
for ev, scenes in by_event.items():
    random.shuffle(scenes)
    val_scenes.update(scenes[:max(1, round(0.15 * len(scenes)))])

val_rec = [r for r in records if r[0] in val_scenes]
print("Validation scenes:", len(val_scenes), "| buildings:", len(val_rec))
print("Per class:", np.bincount([r[1] for r in val_rec], minlength=4).tolist())

def crop(img, box):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(max(x1 - x0, y1 - y0) * 0.75, 16)
    c = img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    return np.asarray(c.resize((SIZE, SIZE), Image.BILINEAR))

by_scene = defaultdict(list)
for r in val_rec:
    by_scene[r[0]].append(r)

pre_l, post_l, y_l = [], [], []
for i, (scene, lst) in enumerate(by_scene.items()):
    pre = Image.open(os.path.join(DATA, "images", scene + "_pre_disaster.png")).convert("RGB")
    post = Image.open(os.path.join(DATA, "images", scene + "_post_disaster.png")).convert("RGB")
    for r in lst:
        pre_l.append(crop(pre, r[2])); post_l.append(crop(post, r[2])); y_l.append(r[1])
    if i % 50 == 0:
        print(f"scene {i}/{len(by_scene)}")

np.savez("cache_val_full.npz", pre=np.array(pre_l), post=np.array(post_l), y=np.array(y_l))
print("Saved cache_val_full.npz")
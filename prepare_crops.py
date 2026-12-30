import os, re, json, glob, random
import numpy as np
from PIL import Image
from collections import defaultdict

DATA = os.environ.get("XBD_TRAIN_DIR", r"C:\xbd\train")
OUT = "cache.npz"

QUICK = False        # True = small test run, False = full run
SIZE = 64
CAP_TRAIN = 300 if QUICK else 5000   # max buildings per class (train)
CAP_VAL = 100 if QUICK else 1000     # max buildings per class (validation)
SEED = 2025
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
random.seed(SEED)

def get_box(wkt):
    pts = re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", wkt)
    xs = [float(a) for a, b in pts]
    ys = [float(b) for a, b in pts]
    return min(xs), min(ys), max(xs), max(ys)

# 1. Read all post-disaster labels
records = []   # (scene, class_index, box)
files = sorted(glob.glob(os.path.join(DATA, "labels", "*_post_disaster.json")))
for f in files:
    scene = os.path.basename(f).replace("_post_disaster.json", "")
    with open(f) as fh:
        d = json.load(fh)
    for feat in d["features"]["xy"]:
        sub = feat["properties"].get("subtype")
        if sub in CLASSES:
            records.append((scene, CLASSES.index(sub), get_box(feat["wkt"])))
print("Total buildings:", len(records))

# 2. Split scenes 85/15 inside each disaster event (no scene is in both sets)
by_event = defaultdict(list)
for s in sorted({r[0] for r in records}):
    by_event[s.split("_")[0]].append(s)
val_scenes = set()
for ev, scenes in by_event.items():
    random.shuffle(scenes)
    n_val = max(1, round(0.15 * len(scenes)))
    val_scenes.update(scenes[:n_val])

train_rec = [r for r in records if r[0] not in val_scenes]
val_rec = [r for r in records if r[0] in val_scenes]

# 3. Balance classes with a cap per class
def cap(recs, n):
    out = []
    for c in range(4):
        cls = [r for r in recs if r[1] == c]
        random.shuffle(cls)
        out += cls[:n]
    return out

train_rec = cap(train_rec, CAP_TRAIN)
val_rec = cap(val_rec, CAP_VAL)
items = [(r, 0) for r in train_rec] + [(r, 1) for r in val_rec]   # 1 = validation
print("Train buildings:", len(train_rec), "| Val buildings:", len(val_rec))

# 4. Cut the building pictures, one scene at a time
by_scene = defaultdict(list)
for r, is_val in items:
    by_scene[r[0]].append((r, is_val))

def crop(img, box):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(max(x1 - x0, y1 - y0) * 0.75, 16)
    c = img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    return np.asarray(c.resize((SIZE, SIZE), Image.BILINEAR))

pre_list, post_list, y_list, v_list = [], [], [], []
for i, (scene, lst) in enumerate(by_scene.items()):
    pre = Image.open(os.path.join(DATA, "images", scene + "_pre_disaster.png")).convert("RGB")
    post = Image.open(os.path.join(DATA, "images", scene + "_post_disaster.png")).convert("RGB")
    for r, is_val in lst:
        pre_list.append(crop(pre, r[2]))
        post_list.append(crop(post, r[2]))
        y_list.append(r[1])
        v_list.append(is_val)
    if i % 100 == 0:
        print(f"scene {i}/{len(by_scene)}")

np.savez(OUT, pre=np.array(pre_list), post=np.array(post_list),
         y=np.array(y_list), is_val=np.array(v_list))
print("Saved", OUT)
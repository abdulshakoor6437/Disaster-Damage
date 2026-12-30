import os, re, json, glob, time
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torchvision import models
from sklearn.metrics import (f1_score, classification_report, confusion_matrix,
                             balanced_accuracy_score)

TEST = os.environ.get("XBD_TEST_DIR", r"C:\xbd\test")
MODEL = "best_model.pth"
SIZE = 64                       # must match the model (the first model used 64)
RESULT_FILE = "test_results.json"
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Safety lock: the test set is used only once
if os.path.exists(RESULT_FILE):
    print("The test evaluation was already run. Results are in", RESULT_FILE)
    print(open(RESULT_FILE).read())
    raise SystemExit

class SiameseNet(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.resnet18(weights=None)
        m.fc = nn.Identity()
        self.enc = m
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(512 * 3, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, 4))
    def forward(self, a, b):
        fa, fb = self.enc(a), self.enc(b)
        return self.head(torch.cat([fa, fb, (fa - fb).abs()], 1))

model = SiameseNet()
model.load_state_dict(torch.load(MODEL))
model.eval()
torch.set_num_threads(os.cpu_count())

def get_box(wkt):
    pts = re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", wkt)
    xs = [float(a) for a, b in pts]
    ys = [float(b) for a, b in pts]
    return min(xs), min(ys), max(xs), max(ys)

def crop(img, box):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(max(x1 - x0, y1 - y0) * 0.75, 16)
    c = img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    return np.asarray(c.resize((SIZE, SIZE), Image.BILINEAR))

def to_t(x):
    return torch.from_numpy((x.astype(np.float32) / 255 - MEAN) / STD).permute(0, 3, 1, 2)

files = sorted(glob.glob(os.path.join(TEST, "labels", "*_post_disaster.json")))
print("Test scenes:", len(files))
y_true, y_pred = [], []
t0 = time.time()
for i, f in enumerate(files):
    scene = os.path.basename(f).replace("_post_disaster.json", "")
    feats = json.load(open(f))["features"]["xy"]
    items = [(CLASSES.index(ft["properties"]["subtype"]), get_box(ft["wkt"]))
             for ft in feats if ft["properties"].get("subtype") in CLASSES]
    if not items:
        continue
    pre = Image.open(os.path.join(TEST, "images", scene + "_pre_disaster.png")).convert("RGB")
    post = Image.open(os.path.join(TEST, "images", scene + "_post_disaster.png")).convert("RGB")
    a = np.array([crop(pre, b) for _, b in items])
    b = np.array([crop(post, b) for _, b in items])
    with torch.no_grad():
        for s in range(0, len(items), 128):
            out = model(to_t(a[s:s + 128]), to_t(b[s:s + 128]))
            y_pred += out.argmax(1).tolist()
    y_true += [c for c, _ in items]
    if i % 100 == 0:
        print(f"scene {i}/{len(files)} | {len(y_true)} buildings | {time.time()-t0:.0f}s")

y_true, y_pred = np.array(y_true), np.array(y_pred)
print("\nTest buildings:", len(y_true))
print("Buildings per class:", np.bincount(y_true, minlength=4).tolist())

# A) Balanced test subset (up to 1000 per class, same style as the validation set)
rng = np.random.RandomState(2025)
idx = np.concatenate([rng.permutation(np.where(y_true == c)[0])[:1000] for c in range(4)])
bt, bp = y_true[idx], y_pred[idx]
print("\n=== A) BALANCED test subset (comparable to the validation result) ===")
print(f"accuracy {np.mean(bt == bp):.3f} | macro-F1 {f1_score(bt, bp, average='macro'):.3f}")
print(classification_report(bt, bp, target_names=CLASSES, digits=3))
print(confusion_matrix(bt, bp))

# B) All test buildings (natural, imbalanced distribution)
print("\n=== B) ALL test buildings (real class distribution) ===")
print(f"accuracy {np.mean(y_true == y_pred):.3f} | macro-F1 {f1_score(y_true, y_pred, average='macro'):.3f}"
      f" | balanced accuracy {balanced_accuracy_score(y_true, y_pred):.3f}")
print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3))
print(confusion_matrix(y_true, y_pred))

json.dump({
    "n_test_buildings": int(len(y_true)),
    "balanced_accuracy_1000_per_class": float(np.mean(bt == bp)),
    "balanced_macro_f1": float(f1_score(bt, bp, average="macro")),
    "all_accuracy": float(np.mean(y_true == y_pred)),
    "all_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
}, open(RESULT_FILE, "w"), indent=2)
print("\nSaved", RESULT_FILE, "- the test set must not be used again to change the model.")
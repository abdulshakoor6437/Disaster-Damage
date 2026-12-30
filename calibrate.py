import numpy as np, torch, torch.nn as nn, json
from torchvision import models
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report, confusion_matrix

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TTA = False   # set True later (about 8x slower)

d = np.load("cache_val_full.npz")
pre, post, y = d["pre"], d["post"], d["y"]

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
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

def to_t(x):
    return torch.from_numpy((x.astype(np.float32) / 255 - MEAN) / STD).permute(0, 3, 1, 2)

variants = [(k, f) for k in range(4) for f in (0, 1)] if TTA else [(0, 0)]
logp = []
with torch.no_grad():
    for s in range(0, len(y), 256):
        a, b = to_t(pre[s:s + 256]), to_t(post[s:s + 256])
        p = 0
        for k, f in variants:
            aa, bb = torch.rot90(a, k, (2, 3)), torch.rot90(b, k, (2, 3))
            if f:
                aa, bb = aa.flip(3), bb.flip(3)
            p = p + torch.softmax(model(aa, bb), 1)
        logp.append(np.log((p / len(variants)).numpy() + 1e-9))
        if (s // 256) % 20 == 0:
            print(f"{s}/{len(y)}")
logp = np.concatenate(logp)

prior = np.bincount(y, minlength=4) / len(y)
print("Real class frequencies:", np.round(prior, 3).tolist())
print("\n tau | natural acc | natural macroF1 | balanced acc | precision (minor, major, destroyed)")
best_tau, best_f1 = 0.0, -1
for tau in [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
    pred = (logp + tau * np.log(prior)).argmax(1)
    acc = np.mean(pred == y)
    f1 = f1_score(y, pred, average="macro")
    bal = balanced_accuracy_score(y, pred)
    prec = [np.sum((pred == c) & (y == c)) / max(1, np.sum(pred == c)) for c in (1, 2, 3)]
    print(f" {tau:4.2f} |   {acc:.3f}     |     {f1:.3f}       |    {bal:.3f}     | "
          + ", ".join(f"{p:.2f}" for p in prec))
    if f1 > best_f1:
        best_tau, best_f1 = tau, f1

print("\nBest tau on natural macro-F1:", best_tau)
pred = (logp + best_tau * np.log(prior)).argmax(1)
print(classification_report(y, pred, target_names=CLASSES, digits=3))
print(confusion_matrix(y, pred))
json.dump({"tau": best_tau, "prior": prior.tolist(), "tta": TTA}, open("calib.json", "w"))
print("Saved calib.json")
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torchvision import models

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
BATCH = 64

for required in ("cache2.npz", "best_model.pth"):
    if not os.path.isfile(required):
        raise FileNotFoundError(f"Required input not found: {required}")
model2_path = "best_model2.pth" if os.path.isfile("best_model2.pth") else "candidate_model2.pth"
if not os.path.isfile(model2_path):
    raise FileNotFoundError(
        "Model 2 checkpoint is unavailable; complete train_crops2.py first."
    )

torch.set_num_threads(os.cpu_count() or 1)
d = np.load("cache2.npz")
pre, post, y, is_val = d["pre"], d["post"], d["y"], d["is_val"]
va = np.where(is_val == 1)[0]
print(f"Validation examples: {len(va)}")
print("All options use identical 80x80 validation crops from cache2.npz.")
print(
    "Model 1 is fully convolutional before its global-pooling/classification head, "
    "so its ResNet18 weights accept 80x80 directly; no resize or re-crop is needed."
)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return len(va)

    def __getitem__(self, i):
        j = va[i]

        def prep(x):
            x = (x.astype(np.float32) / 255 - MEAN) / STD
            return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

        return prep(pre[j]), prep(post[j]), int(y[j])


class SiameseNet(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.resnet18(weights=None)
        m.fc = nn.Identity()
        self.enc = m
        self.head = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(512 * 3, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, 4)
        )

    def forward(self, a, b):
        fa, fb = self.enc(a), self.enc(b)
        return self.head(torch.cat([fa, fb, (fa - fb).abs()], 1))


def load_model(path):
    model = SiameseNet()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


model1 = load_model("best_model.pth")
model2 = load_model(model2_path)
print(f"Model 2 checkpoint: {model2_path}")
loader = torch.utils.data.DataLoader(DS(), batch_size=BATCH, shuffle=False, num_workers=0)


def predict(model, a, b, tta=False):
    if not tta:
        return torch.softmax(model(a, b), dim=1)
    probabilities = []
    for k in range(4):
        ar, br = torch.rot90(a, k, dims=(-2, -1)), torch.rot90(b, k, dims=(-2, -1))
        probabilities.append(torch.softmax(model(ar, br), dim=1))
        probabilities.append(
            torch.softmax(model(torch.flip(ar, (-1,)), torch.flip(br, (-1,))), dim=1)
        )
    return torch.stack(probabilities, dim=0).mean(dim=0)


names = ("a) model 1", "b) model 2", "c) model 2 + TTA", "d) ensemble + TTA")
all_preds = {name: [] for name in names}
all_labels = []
with torch.no_grad():
    for a, b, labels in loader:
        all_labels.extend(labels.tolist())
        p1 = predict(model1, a, b)
        p2 = predict(model2, a, b)
        p2_tta = predict(model2, a, b, tta=True)
        p1_tta = predict(model1, a, b, tta=True)
        all_preds[names[0]].extend(p1.argmax(1).tolist())
        all_preds[names[1]].extend(p2.argmax(1).tolist())
        all_preds[names[2]].extend(p2_tta.argmax(1).tolist())
        all_preds[names[3]].extend(((p1_tta + p2_tta) / 2).argmax(1).tolist())

scores = {}
print("\nValidation scores:")
print("| Option | Accuracy | Macro-F1 |")
print("|---|---:|---:|")
for name in names:
    accuracy = accuracy_score(all_labels, all_preds[name])
    macro = f1_score(all_labels, all_preds[name], average="macro")
    scores[name] = macro
    print(f"| {name} | {accuracy:.4f} | {macro:.4f} |")

best_name = max(names, key=lambda name: scores[name])
best_pred = all_preds[best_name]
print(f"\nBest validation option: {best_name}")
print("\nClassification report:")
print(classification_report(all_labels, best_pred, target_names=CLASSES, digits=4))
print("Confusion matrix (rows = true, columns = predicted):")
print(confusion_matrix(all_labels, best_pred))

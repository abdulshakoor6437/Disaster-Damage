import copy
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torchvision import models

SEED = 2025
EPOCHS = 8
BATCH = 64
PATIENCE = 3
LR_HEAD, LR_ENC = 5e-4, 5e-5
WEIGHT_DECAY = 1e-2
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count() or 1)

for required in ("cache2.npz", "best_model.pth"):
    if not os.path.isfile(required):
        raise FileNotFoundError(f"Required input not found: {required}")
for output in ("curves2.png",):
    if os.path.exists(output):
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

d = np.load("cache2.npz")
pre, post, y, is_val = d["pre"], d["post"], d["y"], d["is_val"]
tr, va = np.where(is_val == 0)[0], np.where(is_val == 1)[0]
print("train:", len(tr), "val:", len(va), flush=True)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DS(torch.utils.data.Dataset):
    def __init__(self, idx, augment):
        self.idx, self.augment = idx, augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        a, b = pre[j], post[j]
        if self.augment:
            k = random.randint(0, 3)
            a, b = np.rot90(a, k), np.rot90(b, k)
            if random.random() < 0.5:
                a, b = a[:, ::-1], b[:, ::-1]
            f = random.uniform(0.9, 1.1)
            a = np.clip(a * f, 0, 255)
            b = np.clip(b * f, 0, 255)

        def prep(x):
            x = (np.ascontiguousarray(x).astype(np.float32) / 255 - MEAN) / STD
            return torch.from_numpy(x).permute(2, 0, 1)

        return prep(a), prep(b), int(y[j])


train_dl = torch.utils.data.DataLoader(
    DS(tr, True), batch_size=BATCH, shuffle=True, num_workers=0
)
val_dl = torch.utils.data.DataLoader(
    DS(va, False), batch_size=BATCH, shuffle=False, num_workers=0
)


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


model = SiameseNet()
state = torch.load("best_model.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state)
print("Loaded best_model.pth without downloading ImageNet weights.", flush=True)
started = time.perf_counter()

loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)


def run(dl, training, optimizer=None):
    model.train(training)
    losses, preds, labels = [], [], []
    with torch.set_grad_enabled(training):
        for a, b, targets in dl:
            out = model(a, b)
            loss = loss_fn(out, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            losses.append(loss.item())
            preds.extend(out.argmax(1).tolist())
            labels.extend(targets.tolist())
    return (
        float(np.mean(losses)),
        accuracy_score(labels, preds),
        f1_score(labels, preds, average="macro"),
        labels,
        preds,
    )


baseline_loss, baseline_acc, baseline_f1, _, _ = run(val_dl, False)
print(
    f"80x80 validation baseline (loaded model 1) | loss {baseline_loss:.4f} "
    f"acc {baseline_acc:.4f} macroF1 {baseline_f1:.4f}",
    flush=True,
)

opt = torch.optim.AdamW(
    [
        {"params": model.enc.parameters(), "lr": LR_ENC},
        {"params": model.head.parameters(), "lr": LR_HEAD},
    ],
    weight_decay=WEIGHT_DECAY,
)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
hist = {"tl": [], "vl": [], "ta": [], "va": [], "vf": []}
best_candidate, best_candidate_state = -1.0, None
best_saved, bad = baseline_f1, 0
epoch_durations = []

for ep in range(1, EPOCHS + 1):
    t0 = time.perf_counter()
    tl, ta, _, _, _ = run(train_dl, True, opt)
    vl, vacc, vf, _, _ = run(val_dl, False)
    sched.step()
    elapsed = time.perf_counter() - t0
    epoch_durations.append(elapsed)
    for key, value in zip(
        ("tl", "vl", "ta", "va", "vf"),
        (tl, vl, ta, vacc, vf),
    ):
        hist[key].append(value)
    gap = ta - vacc
    note = "OK"
    if ta < 0.55 and vacc < 0.55:
        note = "possible UNDERFITTING"
    elif gap > 0.15:
        note = "possible OVERFITTING"
    print(
        f"epoch {ep:2d} | {elapsed:5.0f}s | train loss {tl:.3f} acc {ta:.3f} | "
        f"val loss {vl:.3f} acc {vacc:.3f} macroF1 {vf:.3f} | "
        f"gap {gap:+.3f} | {note}",
        flush=True,
    )

    if vf > best_candidate:
        best_candidate = vf
        best_candidate_state = copy.deepcopy(model.state_dict())
    if vf > best_saved:
        best_saved, bad = vf, 0
        torch.save(model.state_dict(), "best_model2.pth")
        print(
            f"Saved best_model2.pth: validation macro-F1 {vf:.4f} "
            f"> baseline {baseline_f1:.4f}",
            flush=True,
        )
    else:
        bad += 1
        if bad >= PATIENCE:
            print("Early stopping (no improvement over baseline)", flush=True)
            break

if best_candidate_state is not None:
    torch.save(best_candidate_state, "candidate_model2.pth")
    print(
        f"Saved candidate_model2.pth for validation comparison; "
        f"best candidate macro-F1 {best_candidate:.4f}.",
        flush=True,
    )
else:
    raise RuntimeError("Training completed without producing a candidate checkpoint.")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(hist["tl"], label="train")
plt.plot(hist["vl"], label="val")
plt.title("Loss")
plt.xlabel("epoch")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(hist["ta"], label="train acc")
plt.plot(hist["va"], label="val acc")
plt.plot(hist["vf"], label="val macro-F1")
plt.title("Accuracy")
plt.xlabel("epoch")
plt.legend()
plt.tight_layout()
plt.savefig("curves2.png", dpi=150)
print("Saved curves2.png", flush=True)
print(
    "Epoch durations after epoch 1 (seconds): "
    + ", ".join(f"{duration:.1f}" for duration in epoch_durations[1:]),
    flush=True,
)
print(f"Total training script time: {time.perf_counter() - started:.1f}s", flush=True)
if not os.path.exists("best_model2.pth"):
    print(
        "No best_model2.pth saved: no epoch beat the loaded-model validation baseline.",
        flush=True,
    )

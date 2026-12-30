"""Run inference on a single pre/post disaster image pair.

Saves:
- <out>: color-coded damage map PNG (bg=dark, no=green, minor=yellow, major=orange, destroyed=red)
- <stem>_building.png: binary building mask PNG
- <stem>_overlay.png: side-by-side Pre | Post | Predicted Damage panel
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import IMAGENET_MEAN, IMAGENET_STD, colorize_damage
from model import SiameseUNet


def _to_tensor(path: str, device: torch.device) -> tuple[np.ndarray, torch.Tensor]:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1))).unsqueeze(0).to(device)
    return rgb, tensor


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict building damage map for a single pre/post pair.")
    ap.add_argument("pre", help="Path to pre-disaster PNG")
    ap.add_argument("post", help="Path to post-disaster PNG")
    ap.add_argument("--checkpoint", default="outputs/best_model.pth", help="Path to trained checkpoint")
    ap.add_argument("--out", default="outputs/prediction.png", help="Output damage map path")
    ap.add_argument("--threshold", type=float, default=0.5, help="Binary building probability threshold")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    settings = ck.get("settings", {})
    model = SiameseUNet(
        backbone=settings.get("backbone", "resnet34"),
        pretrained=False,
        dropout=float(settings.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    pre_rgb, pre_t = _to_tensor(args.pre, device)
    post_rgb, post_t = _to_tensor(args.post, device)

    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(pre_t, post_t)
        building = (torch.sigmoid(outputs["building"])[0, 0].cpu().numpy() > args.threshold)
        damage = outputs["damage"].argmax(dim=1)[0].cpu().numpy()
        damage[~building] = 0

    damage_rgb = colorize_damage(damage)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(damage_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_path.with_name(f"{out_path.stem}_building.png")), building.astype(np.uint8) * 255)

    panel = np.concatenate([pre_rgb, post_rgb, damage_rgb], axis=1)
    cv2.imwrite(str(out_path.with_name(f"{out_path.stem}_overlay.png")), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    print(f"Saved damage map: {out_path}")
    print(f"Saved building mask: {out_path.with_name(f'{out_path.stem}_building.png')}")
    print(f"Saved side-by-side overlay: {out_path.with_name(f'{out_path.stem}_overlay.png')}")


if __name__ == "__main__":
    main()

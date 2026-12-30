"""CPU building localization using the published xView2 baseline weights."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
# Chainer 7 predates NumPy 2.0's removal of np.sctypes. Its model math is
# compatible with NumPy 2 once the legacy dtype lookup is restored.
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [np.bool_, np.object_, np.bytes_, np.str_, np.void],
    }

import chainer
from chainer import Variable, serializers
from simplification.cutil import simplify_coords_vwp

from xview2_unet import UNet


class XView2Localizer:
    """Frozen xView2 baseline localization U-Net, run on CPU."""

    def __init__(self, weights_path: str | Path, mean_path: str | Path) -> None:
        self.model = UNet()
        serializers.load_npz(str(weights_path), self.model)
        self.mean = np.load(str(mean_path))[None, None, :]

    def _score(self, image: np.ndarray) -> np.ndarray:
        height, width, _ = image.shape
        padded_height = int(np.ceil(height / 16.0) * 16)
        padded_width = int(np.ceil(width / 16.0) * 16)
        top = (padded_height - height) // 2
        left = (padded_width - width) // 2
        bottom_pad = padded_height - height - top
        right_pad = padded_width - width - left
        padded = np.pad(image, ((top, bottom_pad), (left, right_pad), (0, 0)), "symmetric")
        normalized = ((padded - self.mean) / 255.0).transpose(2, 0, 1)[None].astype(np.float32)
        x = Variable(np.ascontiguousarray(normalized))
        with chainer.using_config("device", -1), chainer.using_config("train", False):
            score = chainer.functions.softmax(self.model.forward(x)).data[0]
        return score[:, top : top + height, left : left + width]

    def detect(self, image: np.ndarray) -> list[list[tuple[float, float]]]:
        """Return one closed pixel-coordinate contour for each baseline instance."""
        score = self._score(np.asarray(image, dtype=np.uint8))
        building_mask = (np.argmax(score, axis=0) == 1).astype(np.uint8)
        padded = cv2.copyMakeBorder(building_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        found = cv2.findContours(padded, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, offset=(-1, -1))
        contours = found[0] if len(found) == 2 else found[1]
        result: list[list[tuple[float, float]]] = []
        for contour in contours:
            points = contour.reshape(-1, 2)
            if len(points) < 3:
                continue
            simplified = simplify_coords_vwp(points, 0.3)
            if len(simplified) < 3:
                continue
            polygon = [(float(x), float(y)) for x, y in simplified]
            polygon.append(polygon[0])
            result.append(polygon)
        return result

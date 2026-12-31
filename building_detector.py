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

    @staticmethod
    def _split_merged_mask(mask: np.ndarray, min_distance: int) -> list[tuple[np.ndarray, int, int]]:
        """Split connected foreground blobs using distance peaks and watershed."""
        if min_distance < 1:
            raise ValueError("min_distance must be a positive integer.")
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        instances: list[tuple[np.ndarray, int, int]] = []
        kernel_size = max(3, int(min_distance) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        for component_id in range(1, count):
            x, y, width, height, area = [int(v) for v in stats[component_id]]
            component = (labels[y:y + height, x:x + width] == component_id).astype(np.uint8)
            if area < max(64, min_distance * min_distance * 2):
                instances.append((component, x, y))
                continue
            distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
            local_max = cv2.dilate(distance, kernel)
            peaks = ((distance >= local_max - 1e-5) & (distance >= max(2.0, min_distance * 0.25))).astype(np.uint8)
            peak_count, peak_labels = cv2.connectedComponents(peaks, connectivity=8)
            if peak_count <= 2:
                instances.append((component, x, y))
                continue

            markers = np.zeros(component.shape, dtype=np.int32)
            markers[component == 0] = 1
            for peak_id in range(1, peak_count):
                markers[peak_labels == peak_id] = peak_id + 1
            maximum = max(float(distance.max()), 1.0)
            surface = np.full(component.shape, 255, dtype=np.uint8)
            inside = component != 0
            surface[inside] = np.clip((maximum - distance[inside]) * (255.0 / maximum), 0, 255).astype(np.uint8)
            cv2.watershed(cv2.cvtColor(surface, cv2.COLOR_GRAY2BGR), markers)
            split_count = 0
            for seed_id in range(2, peak_count + 1):
                region = ((markers == seed_id) & inside).astype(np.uint8)
                if np.count_nonzero(region) > 0:
                    instances.append((region, x, y))
                    split_count += 1
            if split_count <= 1:
                if split_count == 1:
                    instances.pop()
                instances.append((component, x, y))
        return instances

    def detect(self, image: np.ndarray, split_min_distance: int | None = None) -> list[list[tuple[float, float]]]:
        """Return closed pixel-coordinate contours; optionally split merged blobs."""
        score = self._score(np.asarray(image, dtype=np.uint8))
        building_mask = (np.argmax(score, axis=0) == 1).astype(np.uint8)
        return self.postprocess_mask(building_mask, split_min_distance)

    @classmethod
    def postprocess_mask(
        cls, building_mask: np.ndarray, split_min_distance: int | None = None
    ) -> list[list[tuple[float, float]]]:
        """Convert a building mask to polygons with optional watershed splitting."""
        if split_min_distance is None:
            padded = cv2.copyMakeBorder(building_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            found = cv2.findContours(padded, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, offset=(-1, -1))
            contours = found[0] if len(found) == 2 else found[1]
        else:
            contours = []
            for instance, offset_x, offset_y in cls._split_merged_mask(building_mask, int(split_min_distance)):
                found = cv2.findContours(instance, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in found[0] if len(found) == 2 else found[1]:
                    contour = contour.copy()
                    contour[:, 0, 0] += offset_x
                    contour[:, 0, 1] += offset_y
                    contours.append(contour)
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

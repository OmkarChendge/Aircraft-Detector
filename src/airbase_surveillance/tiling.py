"""Split large satellite images into overlapping tiles and merge detections back.

Small aircraft can disappear when a large image is shrunk to 640 px. Running the
model on overlapping tiles keeps them at full resolution.
"""
from typing import Dict, Iterator, List, Tuple

import numpy as np


def tile_positions(width: int, height: int, tile: int = 640, overlap: float = 0.2) -> List[Tuple[int, int]]:
    """Top-left (x, y) of every tile needed to cover a width x height image."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    step = max(1, int(tile * (1 - overlap)))

    def starts(length):
        if length <= tile:
            return [0]
        s = list(range(0, length - tile, step))
        s.append(length - tile)  # last tile flush with the edge
        return sorted(set(s))

    return [(x, y) for y in starts(height) for x in starts(width)]


def iter_tiles(image: np.ndarray, tile: int = 640, overlap: float = 0.2) -> Iterator[Tuple[int, int, np.ndarray]]:
    """Yield (x, y, tile_image) for an H x W x C image."""
    h, w = image.shape[:2]
    for x, y in tile_positions(w, h, tile, overlap):
        yield x, y, image[y:y + tile, x:x + tile]


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU between one box and many boxes, all as [x1, y1, x2, y2]."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def merge_detections(detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
    """Class-wise non-maximum suppression over detections gathered from all tiles.

    Each detection is a dict with keys: 'class', 'conf', 'box' ([x1, y1, x2, y2] in full-image pixels).
    """
    kept: List[Dict] = []
    for cls in sorted({d["class"] for d in detections}):
        group = sorted((d for d in detections if d["class"] == cls), key=lambda d: d["conf"], reverse=True)
        boxes = np.array([d["box"] for d in group], dtype=float)
        alive = np.ones(len(group), dtype=bool)
        for i in range(len(group)):
            if not alive[i]:
                continue
            kept.append(group[i])
            rest = np.where(alive)[0]
            rest = rest[rest > i]
            if len(rest):
                ious = box_iou(boxes[i], boxes[rest])
                alive[rest[ious > iou_threshold]] = False
    return sorted(kept, key=lambda d: d["conf"], reverse=True)

"""YOLOv8 aircraft detector with optional tiled inference for large satellite images."""
from typing import Dict, List

import numpy as np

from .tiling import iter_tiles, merge_detections

# One BGR colour per class: Fighter jet, Aircraft, Helicopter
COLORS = {"Fighter jet": (255, 64, 0), "Aircraft": (230, 200, 0), "Helicopter": (255, 255, 255)}


class AircraftDetector:
    def __init__(self, weights: str = "weights/best.pt", conf: float = 0.25, iou: float = 0.5,
                 imgsz: int = 640, device: str = "0"):
        from ultralytics import YOLO  # imported here so the rest of the package works without it

        self.model = YOLO(weights, task="detect")
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        self.names = self.model.names

    def _predict(self, image: np.ndarray, offset=(0, 0)) -> List[Dict]:
        r = self.model.predict(image, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                               device=self.device, verbose=False)[0]
        ox, oy = offset
        dets = []
        for box, cls, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.int().cpu().tolist(),
                                r.boxes.conf.cpu().tolist()):
            x1, y1, x2, y2 = box.tolist()
            dets.append({"class": self.names[cls], "conf": round(float(cf), 4),
                         "box": [x1 + ox, y1 + oy, x2 + ox, y2 + oy]})
        return dets

    def detect(self, image: np.ndarray, tiled: bool = False, tile: int = 640, overlap: float = 0.2) -> List[Dict]:
        """Detect aircraft in a BGR image. With tiled=True, large images are processed in tiles."""
        h, w = image.shape[:2]
        if not tiled or max(h, w) <= tile:
            return self._predict(image)
        dets = []
        for x, y, crop in iter_tiles(image, tile, overlap):
            dets.extend(self._predict(crop, offset=(x, y)))
        return merge_detections(dets, iou_threshold=self.iou)


def draw_detections(image: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """Return a copy of `image` with boxes, labels and a per-class count banner."""
    import cv2

    from .reporting import count_by_class

    out = image.copy()
    for d in detections:
        x1, y1, x2, y2 = map(int, d["box"])
        color = COLORS.get(d["class"], (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f'{d["class"]} {d["conf"]:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    counts = count_by_class(detections)
    banner = " | ".join(f"{k}: {v}" for k, v in counts.items())
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out

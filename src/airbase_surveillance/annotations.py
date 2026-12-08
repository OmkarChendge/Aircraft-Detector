"""Convert LabelMe JSON annotations into YOLO text labels."""
from typing import Dict, List

from . import CLASS_NAMES

# Accept common spellings used while labelling
ALIASES = {
    "fighter jet": 0, "fighterjet": 0, "fighter_jet": 0, "fighter": 0, "jet": 0,
    "aircraft": 1, "airplane": 1, "aeroplane": 1, "plane": 1,
    "helicopter": 2, "heli": 2, "chopper": 2,
}


def class_id(label: str) -> int:
    key = label.strip().lower()
    if key in ALIASES:
        return ALIASES[key]
    raise KeyError(f"Unknown label {label!r}; expected one of {CLASS_NAMES}")


def labelme_to_yolo_lines(data: Dict) -> List[str]:
    """Convert one LabelMe JSON dict to YOLO lines: 'class x_center y_center width height' (normalised)."""
    w, h = float(data["imageWidth"]), float(data["imageHeight"])
    lines = []
    for shape in data.get("shapes", []):
        pts = shape.get("points", [])
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, x2 = max(0.0, min(xs)), min(w, max(xs))
        y1, y2 = max(0.0, min(ys)), min(h, max(ys))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{class_id(shape['label'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines

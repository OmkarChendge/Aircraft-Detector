"""Detect and count aircraft in images, save annotated images and a count report, raise alerts.

Examples:
    python scripts/detect.py --source samples/airbase.png
    python scripts/detect.py --source data/tiles/ --tiled --alert "Fighter jet=5" --alert total=20
"""
import argparse
from pathlib import Path

import cv2

import _paths  # noqa: F401
from airbase_surveillance.detector import AircraftDetector, draw_detections
from airbase_surveillance.reporting import count_by_class, parse_thresholds, write_report

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def collect_images(source: Path):
    if source.is_dir():
        return sorted(f for f in source.iterdir() if f.suffix.lower() in IMG_EXTS)
    return [source]


def main():
    p = argparse.ArgumentParser(description="Aircraft detection, counting and alerts.")
    p.add_argument("--weights", default="weights/best.pt")
    p.add_argument("--source", required=True, type=Path, help="Image file or folder")
    p.add_argument("--conf", default=0.25, type=float)
    p.add_argument("--iou", default=0.5, type=float)
    p.add_argument("--imgsz", default=640, type=int)
    p.add_argument("--device", default="0")
    p.add_argument("--tiled", action="store_true", help="Process large images in overlapping tiles")
    p.add_argument("--tile", default=640, type=int)
    p.add_argument("--overlap", default=0.2, type=float)
    p.add_argument("--alert", action="append", default=[], help="Threshold like 'Fighter jet=5' or 'total=20'")
    p.add_argument("--out", default=Path("results/detect"), type=Path)
    args = p.parse_args()

    images = collect_images(args.source)
    if not images:
        raise SystemExit(f"No images found at {args.source}")
    thresholds = parse_thresholds(args.alert)
    detector = AircraftDetector(args.weights, args.conf, args.iou, args.imgsz, args.device)
    (args.out / "images").mkdir(parents=True, exist_ok=True)

    per_image = {}
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"Skipping unreadable file {path}")
            continue
        dets = detector.detect(img, tiled=args.tiled, tile=args.tile, overlap=args.overlap)
        per_image[path.name] = count_by_class(dets)
        cv2.imwrite(str(args.out / "images" / path.name), draw_detections(img, dets))
        print(f"{path.name}: {per_image[path.name]}")

    report = write_report(per_image, thresholds, args.out)
    print("\nTotals:", report["totals"])
    for a in report["alerts"]:
        print(a)
    print(f"Saved annotated images and report.json / report.csv to {args.out}")


if __name__ == "__main__":
    main()

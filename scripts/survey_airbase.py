"""End-to-end airbase survey: corner coordinates -> map tiles -> satellite images -> detection report.

Downloads imagery from Esri World Imagery for the area inside the four corners, splits it
into tiles of --tile-m metres, runs the detector on each tile and writes a count report.

Example (corners as lat,lon: top-left, top-right, bottom-left, bottom-right):
    python scripts/survey_airbase.py --corners 19.10,72.85 19.10,72.88 19.08,72.85 19.08,72.88 --alert total=30
"""
import argparse
import json
from pathlib import Path

import cv2

import _paths  # noqa: F401
from airbase_surveillance.detector import AircraftDetector, draw_detections
from airbase_surveillance.geo import corners_to_bbox, download_tile, grid_tiles
from airbase_surveillance.reporting import count_by_class, parse_thresholds, write_report


def parse_corner(text):
    lat, lon = (float(v) for v in text.split(","))
    return lat, lon


def main():
    p = argparse.ArgumentParser(description="Survey an airbase area from satellite imagery.")
    p.add_argument("--corners", nargs=4, required=True, type=parse_corner, metavar="LAT,LON")
    p.add_argument("--tile-m", default=500, type=float, help="Tile side length in metres")
    p.add_argument("--tile-px", default=1024, type=int, help="Downloaded tile size in pixels")
    p.add_argument("--weights", default="weights/best.pt")
    p.add_argument("--conf", default=0.25, type=float)
    p.add_argument("--device", default="0")
    p.add_argument("--alert", action="append", default=[])
    p.add_argument("--out", default=Path("results/survey"), type=Path)
    args = p.parse_args()

    bbox = corners_to_bbox(args.corners)
    tiles = grid_tiles(bbox, args.tile_m)
    print(f"Area split into {len(tiles)} tiles of ~{args.tile_m:.0f} m")
    tiles_dir, ann_dir = args.out / "tiles", args.out / "annotated"
    ann_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "tiles.json").parent.mkdir(parents=True, exist_ok=True)
    (args.out / "tiles.json").write_text(json.dumps({"bbox": bbox, "tiles": tiles}, indent=2))

    detector = AircraftDetector(args.weights, conf=args.conf, device=args.device)
    per_tile = {}
    for i, tile in enumerate(tiles):
        name = f"tile_{i:04d}.jpg"
        path = download_tile(tile, tiles_dir / name, size_px=args.tile_px)
        img = cv2.imread(str(path))
        dets = detector.detect(img, tiled=True)
        per_tile[name] = count_by_class(dets)
        cv2.imwrite(str(ann_dir / name), draw_detections(img, dets))
        print(f"{name}: {per_tile[name]}")

    report = write_report(per_tile, parse_thresholds(args.alert), args.out)
    print("\nAirbase totals:", report["totals"])
    for a in report["alerts"]:
        print(a)


if __name__ == "__main__":
    main()

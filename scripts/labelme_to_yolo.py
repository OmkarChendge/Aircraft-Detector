"""Convert a folder of LabelMe JSON files into YOLO .txt labels.

Example:
    python scripts/labelme_to_yolo.py --json-dir data/raw/json --out data/raw/labels
"""
import argparse
import json
from pathlib import Path

import _paths  # noqa: F401
from airbase_surveillance.annotations import labelme_to_yolo_lines


def main():
    p = argparse.ArgumentParser(description="LabelMe JSON -> YOLO txt")
    p.add_argument("--json-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.json_dir.glob("*.json"))
    boxes = 0
    for jf in files:
        lines = labelme_to_yolo_lines(json.loads(jf.read_text()))
        (args.out / f"{jf.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        boxes += len(lines)
    print(f"Converted {len(files)} files, {boxes} boxes -> {args.out}")


if __name__ == "__main__":
    main()

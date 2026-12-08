"""Resize images to a fixed square size with padding, keeping the aspect ratio.

Run this BEFORE annotating in LabelMe (the paper's pipeline uses 512 x 512).

Example:
    python scripts/pad_images.py --src data/raw/original --out data/raw/images --size 512
"""
import argparse
from pathlib import Path

import cv2

import _paths  # noqa: F401
from airbase_surveillance.preprocess import pad_resize

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def main():
    p = argparse.ArgumentParser(description="Pad + resize images to a square size.")
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--size", default=512, type=int)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(args.src.iterdir()):
        if f.suffix.lower() not in IMG_EXTS:
            continue
        img = cv2.imread(str(f))
        if img is None:
            print(f"Skipping unreadable file {f.name}")
            continue
        out, _, _ = pad_resize(img, args.size)
        cv2.imwrite(str(args.out / f"{f.stem}.png"), out)
        n += 1
    print(f"Saved {n} images of {args.size}x{args.size} to {args.out}")


if __name__ == "__main__":
    main()

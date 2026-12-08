"""Pad images to a fixed size (optional), split into train/val and write data.yaml.

Example:
    python scripts/prepare_dataset.py --images data/raw/images --labels data/raw/labels --out data/aircraft
"""
import argparse
import random
import shutil
from pathlib import Path

import _paths  # noqa: F401
from airbase_surveillance import CLASS_NAMES

IMG_EXTS = (".png", ".jpg", ".jpeg")


def split_files(files, val_split=0.2, seed=42):
    files = sorted(files)
    random.Random(seed).shuffle(files)
    n_train = int(round((1 - val_split) * len(files)))
    return files[:n_train], files[n_train:]


def main():
    p = argparse.ArgumentParser(description="Prepare a YOLO dataset (train/val split).")
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path, help="Folder with YOLO .txt labels")
    p.add_argument("--out", default=Path("data/aircraft"), type=Path)
    p.add_argument("--val-split", default=0.2, type=float)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--zip", action="store_true", help="Also create <out>.zip for Colab upload")
    args = p.parse_args()

    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    images = [f for f in args.images.iterdir() if f.suffix.lower() in IMG_EXTS]
    if not images:
        raise SystemExit(f"No images found in {args.images}")
    train, val = split_files(images, args.val_split, args.seed)

    for subset, files in (("train", train), ("val", val)):
        missing = 0
        for img in files:
            shutil.copy(img, args.out / "images" / subset / img.name)
            label = args.labels / f"{img.stem}.txt"
            if label.exists():
                shutil.copy(label, args.out / "labels" / subset / label.name)
            else:
                missing += 1  # treated as background images by YOLO
        print(f"{subset}: {len(files)} images ({missing} without labels)")

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n\n"
        f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES}\n"
    )
    print(f"Wrote {args.out / 'data.yaml'}")

    if args.zip:
        print("Wrote", shutil.make_archive(str(args.out), "zip", root_dir=args.out.parent, base_dir=args.out.name))


if __name__ == "__main__":
    main()

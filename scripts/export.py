"""Export trained weights to ONNX (and optionally TensorRT).

Example:
    python scripts/export.py --weights weights/best.pt --format onnx
    python scripts/export.py --weights weights/best.pt --format engine --half   # TensorRT FP16, NVIDIA GPU only
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="Export YOLOv8 weights.")
    p.add_argument("--weights", default="weights/best.pt")
    p.add_argument("--format", default="onnx", choices=["onnx", "engine"])
    p.add_argument("--imgsz", default=640, type=int)
    p.add_argument("--half", action="store_true", help="FP16 (TensorRT)")
    p.add_argument("--device", default="0")
    args = p.parse_args()

    path = YOLO(args.weights).export(format=args.format, imgsz=args.imgsz, half=args.half, device=args.device)
    print(f"Exported: {path}")


if __name__ == "__main__":
    main()

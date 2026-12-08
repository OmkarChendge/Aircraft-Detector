"""Compare inference speed of several model formats on the same video.

Example:
    python scripts/benchmark.py --source samples/S2.mp4 --weights weights/best.pt weights/best.onnx
"""
import argparse
import time

import cv2
from ultralytics import YOLO


def bench(weights, frames, imgsz, device, warmup=10):
    model = YOLO(weights, task="detect")
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, device=device, verbose=False)
    t0 = time.perf_counter()
    for f in frames:
        model.predict(f, imgsz=imgsz, device=device, verbose=False)
    avg = (time.perf_counter() - t0) / len(frames)
    return avg * 1000, 1 / avg


def main():
    p = argparse.ArgumentParser(description="Benchmark .pt vs .onnx vs .engine")
    p.add_argument("--source", required=True)
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--frames", default=300, type=int, help="Number of frames to time")
    p.add_argument("--imgsz", default=640, type=int)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    cap, frames = cv2.VideoCapture(args.source), []
    while len(frames) < args.frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit(f"Could not read frames from {args.source}")

    print(f"| Model | Latency (ms/frame) | FPS |\n|---|---|---|")
    for w in args.weights:
        ms, fps = bench(w, frames, args.imgsz, args.device)
        print(f"| {w} | {ms:.1f} | {fps:.1f} |")


if __name__ == "__main__":
    main()

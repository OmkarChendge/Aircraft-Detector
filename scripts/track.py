"""Detect and track aircraft (e.g. drone or aerial video) in a video, saving an annotated video, a per-frame CSV and FPS.

Example:
    python scripts/track.py --weights weights/best.pt --source samples/S2.mp4 --tracker bytetrack
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="Track aircraft with ByteTrack or BoT-SORT.")
    p.add_argument("--weights", default="weights/best.pt")
    p.add_argument("--source", required=True, help="Path to input video")
    p.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "botsort"])
    p.add_argument("--conf", default=0.15, type=float)
    p.add_argument("--iou", default=0.5, type=float)
    p.add_argument("--imgsz", default=640, type=int)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default="results/tracking", type=Path)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.source).stem}_{args.tracker}"
    out_video, out_csv = args.out / f"{stem}.mp4", args.out / f"{stem}.csv"

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.source}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    frame_id, times, track_ids = 0, [], set()
    with open(out_csv, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["frame", "track_id", "class", "conf", "x1", "y1", "x2", "y2"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            r = model.track(frame, tracker=f"{args.tracker}.yaml", persist=True, conf=args.conf,
                            iou=args.iou, imgsz=args.imgsz, device=args.device, verbose=False)[0]
            times.append(time.perf_counter() - t0)

            if r.boxes.id is not None:
                for box, tid, cls, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist(),
                                             r.boxes.cls.int().cpu().tolist(), r.boxes.conf.cpu().tolist()):
                    track_ids.add(tid)
                    log.writerow([frame_id, tid, model.names[cls], round(cf, 3), *box.round(1).tolist()])

            writer.write(r.plot())
            frame_id += 1

    cap.release()
    writer.release()
    if times:
        avg = sum(times) / len(times)
        print(f"Frames: {frame_id} | unique tracks: {len(track_ids)} | "
              f"avg latency: {avg * 1000:.1f} ms | FPS: {1 / avg:.1f}")
    print(f"Saved {out_video} and {out_csv}")


if __name__ == "__main__":
    main()

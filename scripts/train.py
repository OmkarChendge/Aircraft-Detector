"""Fine-tune YOLOv8 on the airbase aircraft dataset.

Example:
    python scripts/train.py --data data/aircraft/data.yaml --epochs 160
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="Train YOLOv8 on the aircraft dataset.")
    p.add_argument("--data", default="data/aircraft/data.yaml")
    p.add_argument("--model", default="yolov8n.pt", help="Starting weights")
    p.add_argument("--epochs", default=160, type=int)
    p.add_argument("--imgsz", default=640, type=int)
    p.add_argument("--batch", default=16, type=int)
    p.add_argument("--device", default="0", help="'0' for first GPU, 'cpu' for CPU")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name", default="aircraft_yolov8n")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, project=args.project, name=args.name, seed=42)
    m = model.val()
    print(f"Precision {m.box.mp:.3f} | Recall {m.box.mr:.3f} | mAP50 {m.box.map50:.3f} | mAP50-95 {m.box.map:.3f}")
    print(f"Best weights: {args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()

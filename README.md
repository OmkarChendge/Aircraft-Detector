# Fighter Hunter: Aircraft Detection and Tracking with YOLOv8

Detects and tracks **fighter jets, aircraft and helicopters** in images and video using a fine-tuned YOLOv8n model, ByteTrack/BoT-SORT tracking and ONNX export.

<!-- Add a GIF or screenshot of the tracked video here: ![demo](docs/demo.gif) -->

## Features
- Fine-tuned **YOLOv8n** detector (3 classes: Fighter jet, Aircraft, Helicopter)
- Multi-object tracking with **ByteTrack** or **BoT-SORT**, plus a per-frame CSV of track IDs and boxes
- Export to **ONNX** (and TensorRT on NVIDIA GPUs) with a speed benchmark script
- Works locally (Windows/Linux) or on **Google Colab**

## Project structure
```
fighter-hunter-yolov8/
├── configs/data.yaml          # dataset config template
├── scripts/
│   ├── prepare_dataset.py     # train/val split + data.yaml
│   ├── train.py               # fine-tune YOLOv8
│   ├── predict.py             # detection on image/folder/video
│   ├── track.py               # tracking + CSV + FPS
│   ├── export.py              # ONNX / TensorRT export
│   └── benchmark.py           # .pt vs .onnx vs .engine speed
├── notebooks/colab_inference_tracking.ipynb
├── weights/                   # put best.pt here (from Releases)
├── samples/                   # test videos (not in git)
├── results/                   # outputs
└── docs/                      # diagrams, demo GIF
```

## Setup
```bash
git clone https://github.com/<your-username>/fighter-hunter-yolov8.git
cd fighter-hunter-yolov8
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```
Download `best.pt` from the **Releases** page into `weights/`.

## Usage

**1. Prepare the dataset** (images + YOLO-format `.txt` labels with the same file names)
```bash
python scripts/prepare_dataset.py --images path/to/images --labels path/to/labels --out data/aircraft
```

**2. Train**
```bash
python scripts/train.py --data data/aircraft/data.yaml --epochs 200 --batch 16
```

**3. Detect**
```bash
python scripts/predict.py --weights weights/best.pt --source samples/S2.mp4
```

**4. Track**
```bash
python scripts/track.py --weights weights/best.pt --source samples/S2.mp4 --tracker bytetrack
python scripts/track.py --weights weights/best.pt --source samples/S2.mp4 --tracker botsort
```
Outputs an annotated video and a CSV (`frame, track_id, class, conf, x1, y1, x2, y2`) in `results/tracking/`.

**5. Export and benchmark**
```bash
python scripts/export.py --weights weights/best.pt --format onnx
python scripts/benchmark.py --source samples/S2.mp4 --weights weights/best.pt weights/best.onnx
```

Use `--device cpu` on any script if you have no GPU.

## Dataset
- Classes: `0 Fighter jet`, `1 Aircraft`, `2 Helicopter`
- Split: 80% train / 20% validation (seed 42)
- Source: _describe where the images came from and how they were labelled_
- The dataset is not included in this repository.

## Results
Training: YOLOv8n, 640×640, 200 epochs, batch 16. Inference tested on a Tesla T4 (Google Colab).

| Metric | Value |
|---|---|
| mAP@0.5 | _fill in from `runs/train/.../results.csv`_ |
| mAP@0.5:0.95 | _fill in_ |
| Precision / Recall | _fill in_ |

| Model | Inference (ms/frame, T4) |
|---|---|
| PyTorch `best.pt` | ~9 ms |
| ONNX `best.onnx` | _re-run with `CUDAExecutionProvider` active_ |

On the test video `S2.mp4` (1,836 frames), the model detected aircraft in about 1,400 frames.

## Notes
- If ONNX looks much slower than PyTorch, check `onnxruntime.get_available_providers()`. When `CUDAExecutionProvider` is missing, ONNX runs on the CPU. After installing `onnxruntime-gpu` in Colab, restart the runtime.
- A low confidence threshold (0.10–0.15) helps tracking keep small, distant aircraft but can add false positives.

## Related work
O. Chendge, review of YOLOv8 for satellite airbase surveillance (2026). _Add the full citation and link._

## Acknowledgements
Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

## Author
**Omkar Chendge**, B.E. AI & ML, University of Mumbai

# Aircraft-Detector: Satellite Image-Based Airbase Surveillance with YOLOv8

Automated detection, counting and monitoring of **fighter jets, aircraft and helicopters** in satellite images of airbases, built on a fine-tuned **YOLOv8n** model.

Manual analysis of satellite imagery is slow and error-prone when many airbases have to be watched at once. This project automates it. You give it an image, a folder of images or the four corner coordinates of an airbase, and it returns annotated images, per-class counts and threshold alerts.

![Training batch with labelled fighter jets (0), aircraft (1) and helicopters (2)](screenshots/train_batch1.jpg)

---

## Highlights

| | |
|---|---|
| **Model** | YOLOv8n fine-tuned from COCO weights, 3 classes |
| **Dataset** | 7,210 satellite images of airbases from more than 15 countries, hand-annotated in LabelMe |
| **Validation mAP@0.5** | **96.9%** (best epoch 156 of 160) |
| **Validation mAP@0.5:0.95** | **66.0%** |
| **Speed** | ~8.9 ms per frame of model inference on an NVIDIA Tesla T4 (PyTorch) |
| **Tests** | 24 automated tests, all passing ([report](results/test_report.txt)) |

---

## Features

1. **Aircraft detection**: three classes (Fighter jet, Aircraft, Helicopter) with bounding boxes and confidence scores.
2. **Counting and reporting**: per-image and total counts per class, saved as `report.json` and `report.csv`.
3. **Threshold alerts**: raises an alert when the number of a class (or the total) exceeds a limit you set, for example `--alert "Fighter jet=5"`.
4. **Tiled inference for large images**: splits big satellite images into overlapping 640 px tiles so small aircraft are not lost when the image is shrunk, then merges duplicate boxes with class-wise non-maximum suppression.
5. **Airbase survey from coordinates**: takes the four corner coordinates of an airbase, divides the area into equal map tiles, downloads each tile from Esri World Imagery, detects and counts aircraft, and produces one combined report.
6. **Video tracking**: follows aircraft across video frames with ByteTrack or BoT-SORT and writes a CSV of track IDs and boxes (for drone or aerial footage).
7. **Data pipeline**: pads images to a fixed size without distortion, converts LabelMe JSON to YOLO labels, and makes a reproducible train/validation split.
8. **Deployment**: exports to ONNX or TensorRT, with a benchmark script that compares their speed.

---

## Architecture

```mermaid
flowchart TB
    subgraph DATA["1. Data preparation"]
        A[Raw satellite images<br/>7,210 images, 15+ countries] --> B[pad_images.py<br/>pad + resize to 512x512]
        B --> C[LabelMe<br/>manual bounding boxes]
        C --> D[labelme_to_yolo.py<br/>JSON to YOLO txt]
        D --> E[prepare_dataset.py<br/>80/20 split + data.yaml]
    end

    subgraph TRAIN["2. Training"]
        E --> F[train.py<br/>YOLOv8n fine-tuning, 160 epochs]
        F --> G[(best.pt)]
        G --> H[export.py<br/>ONNX / TensorRT]
    end

    subgraph INFER["3. Surveillance"]
        I[Airbase corner coordinates] --> J[geo.py<br/>split area into map tiles]
        J --> K[Esri World Imagery<br/>download tile images]
        L[Image or folder] --> M
        K --> M[detector.py<br/>tiled YOLOv8 inference]
        G --> M
        M --> N[tiling.py<br/>merge boxes with NMS]
        N --> O[reporting.py<br/>count per class]
        O --> P{Count above<br/>threshold?}
        P -- yes --> Q[ALERT]
        P -- no --> R[Report]
        O --> S[Annotated images<br/>report.json / report.csv]
    end
```

### Code layout

```
Aircraft-Detector/
├── src/airbase_surveillance/     # core library
│   ├── preprocess.py             # pad + resize without distortion
│   ├── annotations.py            # LabelMe JSON -> YOLO labels
│   ├── tiling.py                 # tile large images, merge detections (NMS)
│   ├── geo.py                    # lat/lon corners -> map tile grid, Esri download
│   ├── reporting.py              # per-class counts, alerts, JSON/CSV reports
│   └── detector.py               # YOLOv8 wrapper + drawing
├── scripts/                      # command-line tools
│   ├── pad_images.py
│   ├── labelme_to_yolo.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── detect.py                 # detect + count + alert on images
│   ├── survey_airbase.py         # full survey from coordinates
│   ├── track.py                  # video tracking (ByteTrack / BoT-SORT)
│   ├── export.py                 # ONNX / TensorRT
│   └── benchmark.py              # speed comparison
├── tests/                        # pytest unit + pipeline tests
├── notebooks/colab_inference_tracking.ipynb
├── configs/data.yaml
├── weights/best.pt               # trained model
├── results/                      # training log, test report
└── screenshots/                  # training curves and sample batches
```

---

## Installation

Requires Python 3.9 or newer. A CUDA GPU is recommended but not required.

```bash
git clone https://github.com/OmkarChendge/Aircraft-Detector.git
cd Aircraft-Detector
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The trained model is included at `weights/best.pt`.

---

## How to run

Add `--device cpu` to any command if you have no GPU.

### Detect and count aircraft in images
```bash
python scripts/detect.py --source path/to/airbase.png
python scripts/detect.py --source path/to/folder/ --tiled --alert "Fighter jet=5" --alert total=20
```
Output in `results/detect/`: annotated images, `report.json` and `report.csv`. Example console output:
```
airbase.png: {'Fighter jet': 6, 'Aircraft': 3, 'Helicopter': 1}
Totals: {'Fighter jet': 6, 'Aircraft': 3, 'Helicopter': 1}
ALERT: Fighter jet count 6 exceeds threshold 5
```

### Survey a whole airbase from coordinates
Give the corners as `lat,lon` in the order top-left, top-right, bottom-left, bottom-right:
```bash
python scripts/survey_airbase.py --corners 19.10,72.85 19.10,72.88 19.08,72.85 19.08,72.88 --tile-m 500 --alert total=30
```
The area is split into tiles of about 500 m. Each tile is downloaded from Esri World Imagery and scanned, and the results go to `results/survey/` (tiles, annotated tiles, `tiles.json` and the report).

### Track aircraft in a video
```bash
python scripts/track.py --source path/to/video.mp4 --tracker bytetrack
```

### Train from scratch
```bash
python scripts/pad_images.py --src data/raw/original --out data/raw/images --size 512
python scripts/labelme_to_yolo.py --json-dir data/raw/json --out data/raw/labels
python scripts/prepare_dataset.py --images data/raw/images --labels data/raw/labels --out data/aircraft
python scripts/train.py --data data/aircraft/data.yaml --epochs 160 --batch 16
```

### Export and benchmark
```bash
python scripts/export.py --weights weights/best.pt --format onnx
python scripts/benchmark.py --source path/to/video.mp4 --weights weights/best.pt weights/best.onnx
```

### Google Colab
Open `notebooks/colab_inference_tracking.ipynb` in Colab with a GPU runtime. It runs detection, ByteTrack vs BoT-SORT tracking, ONNX export and a speed comparison.

### Run the tests
```bash
pytest
```

---

## Dataset

- **7,210 satellite images** of airbases from **more than 15 countries**, covering different layouts, lighting conditions and regions.
- **Classes:** `0` Fighter jet, `1` Aircraft, `2` Helicopter.
- **Pre-processing:** every image padded and resized to 512 × 512 to keep its aspect ratio, then annotated with bounding boxes in **LabelMe**, then converted from JSON to YOLO text labels.
- **Split:** 80% training / 20% validation.
- The dataset is not included in this repository because of its size.

---

## Results

### Training setup
YOLOv8n starting from COCO-pretrained weights. 640 × 640 input, batch 16, 160 epochs (about 82 hours). Mosaic augmentation was switched off for the last 10 epochs, which explains the drop in training loss at epoch 151.

![Validation metrics and losses](screenshots/metrics_summary.png)

### Validation metrics (from [`results/training_results.csv`](results/training_results.csv))

| Metric | Best epoch (156) | Final epoch (160) |
|---|---|---|
| Precision | 93.2% | 93.5% |
| Recall | 95.0% | 94.9% |
| F1-score | 94.1% | 94.2% |
| mAP@0.5 | 96.9% | 96.8% |
| mAP@0.5:0.95 | 66.0% | 65.9% |

### Held-out test set (reported in our paper)

| Precision | Recall | F1-score | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| 95.2% | 91.3% | 93.2% | 97.6% | 66.4% |

### Inference on video (Tesla T4, Google Colab)

| Setting | Result |
|---|---|
| PyTorch `best.pt` | 3.3 ms pre-processing + 8.9 ms inference + 1.4 ms post-processing per frame (~73 FPS) |
| Frames with detections, 1,836-frame test video | 1,474 at conf 0.10 (detection), 1,428 at conf 0.15 (BoT-SORT tracking) |
| ONNX `best.onnx` (11.7 MB) | 114.8 ms per frame in our run. ONNX Runtime fell back to the CPU because the runtime was not restarted after installing `onnxruntime-gpu`, so this is a CPU figure. |

All official Ultralytics training plots:

![Ultralytics training curves](screenshots/training_results.png)

### What the results show
- **High mAP@0.5 (96.9%)** means almost every aircraft is found and placed correctly at the standard overlap threshold.
- **mAP@0.5:0.95 of 66%** is lower because it demands very tight boxes, which is hard for small aircraft only a few pixels wide in satellite images.
- **Validation box loss levels off after about epoch 100** while training loss keeps falling. More epochs would bring little gain, and early stopping around epoch 100–120 would save training time.
- **Limitations:** very small or tightly packed aircraft are the main source of errors. Tiled inference (`--tiled`) helps with these on large images.

### Sample training batches

| | |
|---|---|
| ![batch 0](screenshots/train_batch0.jpg) | ![batch 2](screenshots/train_batch2.jpg) |

---

## Tech stack

Python · Ultralytics YOLOv8 · PyTorch · OpenCV · NumPy · ONNX / ONNX Runtime · TensorRT · LabelMe · Esri World Imagery · pytest · Google Colab

---

## Applications

- Military airbase monitoring and situational awareness
- Civil aviation apron and parking monitoring
- Disaster response (checking airfield status)
- Remote sensing research
- Drone-based aerial surveillance, using the same model on drone footage

---

## Future work

- Oriented bounding boxes (YOLOv8-OBB) for tighter boxes on rotated aircraft
- Larger models (YOLOv8s/m) and higher input resolution for very small aircraft
- A web dashboard showing live counts and alerts per airbase
- Change detection between satellite passes over time
- INT8 TensorRT deployment on edge devices for drones

---

## Publication

Prof. Rashmi Mahajan, Snehal Barkale, Shivraj Chavan, Omkar Chendge, **"Satellite Image-Based Airbase Surveillance and Monitoring Using YOLOv8,"** Department of Artificial Intelligence and Machine Learning, Shivajirao S. Jondhale College of Engineering, Dombivli, University of Mumbai, 2026.

## Team

- **Omkar Chendge**
- Snehal Barkale
- Shivraj Chavan
- Guide: **Prof. Rashmi Mahajan**

Department of AI & ML, Shivajirao S. Jondhale College of Engineering, Dombivli (University of Mumbai)

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), licensed under AGPL-3.0
- Satellite imagery: Esri World Imagery. Use of downloaded imagery is subject to Esri's terms of use.

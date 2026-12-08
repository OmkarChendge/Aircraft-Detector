# Weights

`best.pt` is the trained YOLOv8n model (3 classes: Fighter jet, Aircraft, Helicopter), chosen at epoch 156 of 160.

To create an ONNX version:
```bash
python scripts/export.py --weights weights/best.pt --format onnx
```

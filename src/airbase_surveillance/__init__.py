"""Satellite image-based airbase surveillance with YOLOv8.

Modules:
    preprocess  - pad/resize images to a fixed square size without distortion
    tiling      - split large satellite images into tiles and merge tile detections
    geo         - divide an airbase area (lat/lon corners) into map tiles, fetch imagery
    reporting   - count detections per class, raise threshold alerts, write reports
    detector    - YOLOv8 wrapper that ties the above together
"""

CLASS_NAMES = ["Fighter jet", "Aircraft", "Helicopter"]

__version__ = "1.0.0"

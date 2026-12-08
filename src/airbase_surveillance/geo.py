"""Divide an airbase area given by latitude/longitude corners into equal map tiles
and download satellite imagery for each tile from Esri World Imagery.
"""
import math
from pathlib import Path
from typing import List, Sequence, Tuple

METERS_PER_DEG_LAT = 111_320.0
ESRI_EXPORT_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"

LatLon = Tuple[float, float]
BBox = Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)


def corners_to_bbox(corners: Sequence[LatLon]) -> BBox:
    """Bounding box of the four airbase corners (top-left, top-right, bottom-left, bottom-right)."""
    if len(corners) < 2:
        raise ValueError("Need at least two corners")
    lats = [c[0] for c in corners]
    lons = [c[1] for c in corners]
    for lat, lon in corners:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"Invalid coordinate: {(lat, lon)}")
    return min(lons), min(lats), max(lons), max(lats)


def bbox_size_m(bbox: BBox) -> Tuple[float, float]:
    """Approximate (width_m, height_m) of a bbox, using the latitude at its centre."""
    min_lon, min_lat, max_lon, max_lat = bbox
    mid_lat = math.radians((min_lat + max_lat) / 2)
    width = (max_lon - min_lon) * METERS_PER_DEG_LAT * math.cos(mid_lat)
    height = (max_lat - min_lat) * METERS_PER_DEG_LAT
    return width, height


def grid_tiles(bbox: BBox, tile_m: float = 500.0) -> List[BBox]:
    """Split a bbox into a grid of tiles roughly `tile_m` metres on each side.

    Tiles are returned row by row from the north-west corner.
    """
    if tile_m <= 0:
        raise ValueError("tile_m must be positive")
    min_lon, min_lat, max_lon, max_lat = bbox
    width_m, height_m = bbox_size_m(bbox)
    cols = max(1, math.ceil(width_m / tile_m))
    rows = max(1, math.ceil(height_m / tile_m))
    dlon = (max_lon - min_lon) / cols
    dlat = (max_lat - min_lat) / rows

    tiles = []
    for r in range(rows):
        top = max_lat - r * dlat
        for c in range(cols):
            left = min_lon + c * dlon
            tiles.append((left, top - dlat, left + dlon, top))
    return tiles


def esri_export_params(tile: BBox, size_px: int = 1024) -> dict:
    """Query parameters for an Esri World Imagery export request of one tile."""
    return {
        "bbox": ",".join(f"{v:.7f}" for v in tile),
        "bboxSR": 4326,
        "imageSR": 3857,
        "size": f"{size_px},{size_px}",
        "format": "jpg",
        "f": "image",
    }


def download_tile(tile: BBox, out_path: Path, size_px: int = 1024, timeout: int = 30) -> Path:
    """Download one tile image from Esri World Imagery to `out_path`."""
    import requests

    resp = requests.get(ESRI_EXPORT_URL, params=esri_export_params(tile, size_px), timeout=timeout)
    resp.raise_for_status()
    if not resp.headers.get("Content-Type", "").startswith("image"):
        raise RuntimeError(f"Esri did not return an image for tile {tile}: {resp.text[:200]}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(resp.content)
    return out_path

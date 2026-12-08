"""Count detected objects per class, raise alerts above thresholds and write reports."""
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List

from . import CLASS_NAMES


def count_by_class(detections: Iterable[Dict], class_names: List[str] = CLASS_NAMES) -> Dict[str, int]:
    """Number of detections per class, always listing every class (0 when absent)."""
    counts = Counter(d["class"] for d in detections)
    result = {name: counts.get(name, 0) for name in class_names}
    for name, n in counts.items():  # keep any unexpected class names too
        result.setdefault(name, n)
    return result


def parse_thresholds(items: Iterable[str]) -> Dict[str, int]:
    """Parse CLI values like 'Fighter jet=5' or 'total=20' into {'Fighter jet': 5, 'total': 20}."""
    thresholds = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Alert must look like 'Class=number', got: {item!r}")
        name, value = item.rsplit("=", 1)
        thresholds[name.strip()] = int(value)
    return thresholds


def check_alerts(counts: Dict[str, int], thresholds: Dict[str, int]) -> List[str]:
    """Alert messages for every class (or 'total') whose count is above its threshold."""
    alerts = []
    total = sum(counts.values())
    for name, limit in thresholds.items():
        value = total if name.lower() == "total" else counts.get(name, 0)
        if value > limit:
            alerts.append(f"ALERT: {name} count {value} exceeds threshold {limit}")
    return alerts


def write_report(per_image: Dict[str, Dict[str, int]], thresholds: Dict[str, int], out_dir: Path) -> Dict:
    """Write report.json and report.csv with per-image and total counts. Returns the report dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    totals: Counter = Counter()
    for counts in per_image.values():
        totals.update(counts)
    totals_dict = {name: totals.get(name, 0) for name in CLASS_NAMES}
    for name, n in totals.items():
        totals_dict.setdefault(name, n)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "images": len(per_image),
        "totals": totals_dict,
        "total_objects": sum(totals_dict.values()),
        "alerts": check_alerts(totals_dict, thresholds),
        "per_image": per_image,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    names = list(totals_dict)
    with open(out_dir / "report.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", *names, "total"])
        for image, counts in per_image.items():
            row = [counts.get(n, 0) for n in names]
            w.writerow([image, *row, sum(row)])
        w.writerow(["TOTAL", *[totals_dict[n] for n in names], report["total_objects"]])
    return report

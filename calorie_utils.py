"""Helpers that turn YOLO detections into a calorie estimate (Calory capstone)."""
import re

import pandas as pd

KCAL_PATTERN = re.compile(r"-\s*(\d+)\s*kal")


def clean_name(name):
    """'Ayam Goreng -260 kal per 100 gr-' -> 'Ayam Goreng'."""
    return name.split(" -")[0].strip()


def parse_class(name):
    """Return (clean name, kcal per portion). Classes without a kcal value (e.g. food-z7P4) get 0."""
    m = KCAL_PATTERN.search(name)
    return clean_name(name), (int(m.group(1)) if m else 0)


def summarize(result):
    """Ultralytics Results -> (per-detection table, per-food summary, total kcal).

    Every detection counts as one portion with the kcal value from its class name.
    Detections of classes with 0 kcal are ignored.
    """
    cls_ids = result.boxes.cls.int().tolist()
    confs = result.boxes.conf.tolist()
    rows = []
    for c, p in zip(cls_ids, confs):
        food, kcal = parse_class(result.names[c])
        rows.append({"food": food, "kcal": kcal, "conf": p})
    det = pd.DataFrame(rows, columns=["food", "kcal", "conf"])
    det = det[det["kcal"] > 0].reset_index(drop=True)
    cols = ["food", "kcal", "count", "avg_conf", "subtotal"]
    if det.empty:
        return det, pd.DataFrame(columns=cols), 0
    summary = det.groupby(["food", "kcal"], as_index=False).agg(
        count=("food", "size"), avg_conf=("conf", "mean"))
    summary["subtotal"] = summary["count"] * summary["kcal"]
    summary = summary.sort_values("subtotal", ascending=False).reset_index(drop=True)
    return det, summary[cols], int(summary["subtotal"].sum())
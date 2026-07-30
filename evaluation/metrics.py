"""Geometry-aware lane detection metrics (F1 @ 50px threshold, per-category)."""
import numpy as np
from collections import defaultdict


def lane_f1(pred_lanes, gt_lanes, img_h=288, img_w=800, threshold=50):
    """
    pred_lanes / gt_lanes: list of (N, 2) arrays of (x, y) pixel coords.
    Returns (precision, recall, f1).
    """
    if len(gt_lanes) == 0 and len(pred_lanes) == 0:
        return 1.0, 1.0, 1.0
    if len(gt_lanes) == 0:
        return 0.0, 1.0, 0.0
    if len(pred_lanes) == 0:
        return 1.0, 0.0, 0.0

    matched_gt = set()
    tp = 0
    for pred in pred_lanes:
        for gi, gt in enumerate(gt_lanes):
            if gi in matched_gt:
                continue
            dist = _lane_distance(pred, gt, img_h)
            if dist < threshold:
                tp += 1
                matched_gt.add(gi)
                break

    fp = len(pred_lanes) - tp
    fn = len(gt_lanes) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _lane_distance(pred, gt, img_h):
    """Mean horizontal distance at shared y-anchor rows."""
    ys = np.linspace(0, img_h - 1, 50)
    pred_x = _interp_lane(pred, ys)
    gt_x   = _interp_lane(gt,   ys)
    valid = (~np.isnan(pred_x)) & (~np.isnan(gt_x))
    if valid.sum() == 0:
        return float("inf")
    return np.abs(pred_x[valid] - gt_x[valid]).mean()


def _interp_lane(lane, ys):
    """Interpolate lane x-coords at given y values."""
    if len(lane) < 2:
        return np.full(len(ys), np.nan)
    lane = lane[np.argsort(lane[:, 1])]
    return np.interp(ys, lane[:, 1], lane[:, 0], left=np.nan, right=np.nan)


class ScenarioMetrics:
    """Accumulate per-category F1 scores."""

    def __init__(self):
        self.records = defaultdict(list)

    def update(self, pred_lanes, gt_lanes, category, img_h=288, img_w=800):
        _, _, f1 = lane_f1(pred_lanes, gt_lanes, img_h, img_w)
        self.records[category].append(f1)
        self.records["overall"].append(f1)

    def summary(self):
        return {cat: float(np.mean(vals)) for cat, vals in self.records.items()}

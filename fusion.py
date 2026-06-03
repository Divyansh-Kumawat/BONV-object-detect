"""
Fuse the visual tracker output with the Kalman motion prediction.

Strategy:
  - Both available + agree (IoU > thr): weighted average, source = "fused"
  - Tracker confident, motion disagrees: trust tracker, re-seed Kalman
  - Tracker low-confidence or lost: trust motion prediction (coast)
  - Long coast without recovery: report "lost"
"""

from __future__ import annotations
from typing import Optional, Tuple
import numpy as np

BBox = Tuple[int, int, int, int]


def _iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x0 = max(ax, bx); y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw); y1 = min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class TrackerFusion:
    def __init__(self, tracker_conf_thr: float = 0.35,
                 iou_agree_thr: float = 0.3,
                 max_coast_frames: int = 30):
        self.tracker_conf_thr = tracker_conf_thr
        self.iou_agree_thr = iou_agree_thr
        self.max_coast_frames = max_coast_frames
        self.coast_count = 0
        self.last_size = None

    def fuse(self,
             tracker_ok: bool,
             tracker_bbox: Optional[BBox],
             tracker_conf: float,
             motion_center: Tuple[float, float],
             motion_conf: float) -> dict:
        mx, my = motion_center

        if tracker_ok and tracker_bbox is not None:
            self.last_size = tracker_bbox[2], tracker_bbox[3]

        if self.last_size is None and tracker_bbox is not None:
            self.last_size = tracker_bbox[2], tracker_bbox[3]

        if self.last_size is not None:
            w, h = self.last_size
            motion_bbox: Optional[BBox] = (int(mx - w / 2), int(my - h / 2), w, h)
        else:
            motion_bbox = None

        if tracker_ok and tracker_conf >= self.tracker_conf_thr and tracker_bbox is not None:
            self.coast_count = 0
            if motion_bbox is not None and _iou(tracker_bbox, motion_bbox) > self.iou_agree_thr:
                # weighted fuse centers
                tx = tracker_bbox[0] + tracker_bbox[2] / 2
                ty = tracker_bbox[1] + tracker_bbox[3] / 2
                wT, wM = tracker_conf, motion_conf
                cx = (tx * wT + mx * wM) / (wT + wM + 1e-6)
                cy = (ty * wT + my * wM) / (wT + wM + 1e-6)
                w, h = tracker_bbox[2], tracker_bbox[3]
                return {
                    "bbox": (int(cx - w / 2), int(cy - h / 2), w, h),
                    "tracker_conf": tracker_conf,
                    "motion_conf": motion_conf,
                    "source": "fused",
                }
            return {
                "bbox": tracker_bbox,
                "tracker_conf": tracker_conf,
                "motion_conf": motion_conf,
                "source": "tracker",
            }

        # Tracker lost / low confidence -> coast on motion
        self.coast_count += 1
        if motion_bbox is None or self.coast_count > self.max_coast_frames:
            return {
                "bbox": None,
                "tracker_conf": tracker_conf,
                "motion_conf": motion_conf,
                "source": "lost",
            }
        return {
            "bbox": motion_bbox,
            "tracker_conf": tracker_conf,
            "motion_conf": motion_conf,
            "source": "motion",
        }

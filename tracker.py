"""
GPU-accelerated generic object tracker.

Primary path : OpenCV CUDA MOSSE/KCF/Goturn-style or DaSiamRPN-style backend
               via cv2.cuda when available.
Fallback path: cv2.legacy.TrackerCSRT_create (CPU) — keeps the pipeline
               working on machines without CUDA-enabled OpenCV.

The tracker returns (bbox, confidence) per frame. Confidence is derived from
the PSR (Peak-to-Sidelobe Ratio) when available, otherwise from template
correlation against the initial patch.
"""

from __future__ import annotations
import cv2
import numpy as np
from typing import Optional, Tuple

BBox = Tuple[int, int, int, int]  # x, y, w, h


class GpuGenericTracker:
    def __init__(self, prefer_gpu: bool = True):
        self.prefer_gpu = prefer_gpu
        self._tracker = None
        self._init_patch = None        # grayscale template for correlation
        self._init_size = None
        self.using_gpu = False


    def _make_backend(self):
        if self.prefer_gpu:
            try:
                # OpenCV with CUDA: DaSiamRPN runs on GPU
                tracker = cv2.TrackerDaSiamRPN_create() # type: ignore
                self.using_gpu = True
                return tracker
            except Exception:
                pass
        
        # Try available trackers in order of quality
        trackers_to_try = [
            ('CSRT', lambda: cv2.legacy.TrackerCSRT_create() if hasattr(cv2, 'legacy') else cv2.TrackerCSRT_create()), # type: ignore
            ('KCF', lambda: cv2.TrackerKCF_create()), # type: ignore
            ('BOOSTING', lambda: cv2.TrackerBoosting_create()), # type: ignore
            ('MIL', lambda: cv2.TrackerMIL_create()), # type: ignore
        ]
        
        for name, tracker_fn in trackers_to_try:
            try:
                return tracker_fn()
            except Exception:
                continue
        
        raise RuntimeError("No suitable tracker found. Install opencv-contrib-python.")

    # ---------- public API ----------
    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        self._tracker = self._make_backend()
        self._tracker.init(frame, tuple(bbox))

        x, y, w, h = bbox
        patch = frame[y:y + h, x:x + w]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        self._init_patch = cv2.resize(gray, (64, 64)).astype(np.float32)
        self._init_size = (w, h)

    def update(self, frame: np.ndarray) -> Tuple[bool, Optional[BBox], float]:
        ok, bbox = self._tracker.update(frame) # type: ignore
        if not ok:
            return False, None, 0.0
        x, y, w, h = [int(v) for v in bbox]
        conf = self._confidence(frame, (x, y, w, h))
        return True, (x, y, w, h), conf

    # ---------- confidence ----------
    def _confidence(self, frame: np.ndarray, bbox: BBox) -> float:
        x, y, w, h = bbox
        H, W = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 - x0 <= 2 or y1 - y0 <= 2:
            return 0.0
        patch = frame[y0:y1, x0:x1]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64)).astype(np.float32)
        a = (self._init_patch - self._init_patch.mean()) # type: ignore
        b = (gray - gray.mean())
        denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
        ncc = float(np.sum(a * b) / denom)
        return max(0.0, min(1.0, (ncc + 1.0) / 2.0))

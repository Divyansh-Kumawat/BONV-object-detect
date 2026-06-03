"""
GPU-Accelerated Tracking of an Unregistered Object Across Video Frames.

Usage:
    python main.py --video path/to/video.mp4 --out output.mp4
    # Draw the initial bbox in the window that appears, press ENTER.

Pipeline per frame:
    1. Kalman predict             -> motion prediction
    2. Visual tracker update      -> bbox + tracker confidence (GPU when available)
    3. Fusion                     -> trusted bbox + source label
    4. Kalman update              -> correct with chosen measurement
    5. Visualization + CSV log    -> per-frame outputs
"""

from __future__ import annotations
import argparse, csv, os, sys
import cv2

from tracker import GpuGenericTracker
from kalman import ConstantVelocityKalman
from fusion import TrackerFusion
from visualization import draw


def motion_confidence(kf: ConstantVelocityKalman) -> float:
    import numpy as np
    trace = float(np.trace(kf.P[:2, :2]))
    return float(max(0.0, min(1.0, 1.0 / (1.0 + trace / 50.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="tracked.mp4")
    ap.add_argument("--log", default="track_log.csv")
    ap.add_argument("--bbox", default=None,
                    help="Optional x,y,w,h to skip the GUI selector")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.video}")

    ok, frame = cap.read()
    if not ok:
        sys.exit("Empty video")

    if args.bbox:
        bbox = tuple(int(v) for v in args.bbox.split(","))
    else:
        # Resize frame for selection if too large
        H, W = frame.shape[:2]
        max_width, max_height = 1200, 800
        scale = 1.0
        display_frame = frame
        if W > max_width or H > max_height:
            scale = min(max_width / W, max_height / H)
            display_frame = cv2.resize(frame, (int(W * scale), int(H * scale)))
        
        # Select ROI on scaled frame
        cv2.namedWindow("Select object, ENTER to confirm", cv2.WINDOW_NORMAL)
        bbox_scaled = cv2.selectROI("Select object, ENTER to confirm", display_frame,
                                    showCrosshair=True, fromCenter=False)
        cv2.destroyAllWindows()
        
        # Scale bbox back to original resolution
        bbox = tuple(int(v / scale) for v in bbox_scaled)
        
        if bbox[2] == 0 or bbox[3] == 0:
            sys.exit("No bbox selected")

    tracker = GpuGenericTracker(prefer_gpu=not args.no_gpu)
    tracker.init(frame, bbox) # type: ignore
    print(f"[init] tracker backend GPU={tracker.using_gpu}")

    kf = ConstantVelocityKalman()
    kf.initialize(bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2)

    fusion = TrackerFusion()

    H, W = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), # type: ignore
                             fps, (W, H))
    
    # Create resizable window that fits on screen
    cv2.namedWindow("tracking", cv2.WINDOW_NORMAL)
    max_width, max_height = 1200, 800
    if W > max_width or H > max_height:
        scale = min(max_width / W, max_height / H)
        cv2.resizeWindow("tracking", int(W * scale), int(H * scale))

    log = open(args.log, "w", newline="")
    csvw = csv.writer(log)
    csvw.writerow(["frame", "x", "y", "w", "h",
                   "tracker_conf", "motion_conf", "source"])

    frame_idx = 0
    while True:
        if frame_idx > 0:
            ok, frame = cap.read()
            if not ok:
                break

        # 1. predict
        mx, my = kf.predict()
        m_conf = motion_confidence(kf)

        # 2. visual tracker
        t_ok, t_bbox, t_conf = tracker.update(frame)

        # 3. fusion
        result = fusion.fuse(t_ok, t_bbox, t_conf, (mx, my), m_conf)

        # 4. kalman update with chosen bbox
        if result["bbox"] is not None:
            x, y, w, h = result["bbox"]
            kf.update(x + w / 2, y + h / 2)

        # 5. log + draw
        if result["bbox"] is not None:
            x, y, w, h = result["bbox"]
        else:
            x = y = w = h = -1
        csvw.writerow([frame_idx, x, y, w, h,
                       f"{t_conf:.3f}", f"{m_conf:.3f}", result["source"]])

        draw(frame, result, kf.velocity)
        writer.write(frame)
        cv2.imshow("tracking", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        frame_idx += 1

    cap.release(); writer.release(); log.close(); cv2.destroyAllWindows()
    print(f"[done] wrote {args.out} and {args.log}")


if __name__ == "__main__":
    main()

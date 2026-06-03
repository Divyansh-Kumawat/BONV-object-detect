"""
Per-frame overlay: bounding box, confidences, trusted source, motion vector.
"""
import cv2

COLORS = {
    "tracker": (0, 255, 0),
    "motion":  (0, 165, 255),
    "fused":   (255, 255, 0),
    "lost":    (0, 0, 255),
}


def draw(frame, result, kalman_velocity=(0.0, 0.0)):
    bbox = result["bbox"]
    src = result["source"]
    color = COLORS.get(src, (200, 200, 200))

    if bbox is not None:
        x, y, w, h = bbox
        box_thickness = 8
        arrow_thickness = 8
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, box_thickness)
        cx, cy = x + w // 2, y + h // 2
        vx, vy = kalman_velocity
        cv2.arrowedLine(frame, (cx, cy),
                        (int(cx + vx * 5), int(cy + vy * 5)),
                        color, arrow_thickness, tipLength=0.55)

    txt = [
        f"source: {src}",
        f"tracker conf: {result['tracker_conf']:.2f}",
        f"motion  conf: {result['motion_conf']:.2f}",
    ]
    # Larger, more readable overlay text (increased further)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 2.0
    thickness = 4
    line_height = 68
    start_y = 40
    for i, line in enumerate(txt):
        y = start_y + line_height * i
        cv2.putText(frame, line, (10, y),
                    font, font_scale, color, thickness, cv2.LINE_AA)
    return frame

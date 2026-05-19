\
from __future__ import annotations

import cv2
import numpy as np

from src.detect import Detection


def draw_detections(frame_bgr: np.ndarray, detections: list[Detection], show_labels: bool = True) -> np.ndarray:
    image = frame_bgr.copy()
    for i, det in enumerate(detections, start=1):
        # Цвет задается только в изображении debug, не в matplotlib.
        color = (0, 230, 255) if det.qr_text else (70, 255, 120)
        cv2.rectangle(image, (det.x_min, det.y_min), (det.x_max, det.y_max), color, 2)

        if show_labels:
            label = f"#{i} q={det.quality:.1f}"
            if det.text:
                first = det.text.splitlines()[0][:22]
                label += f" {first}"
            cv2.rectangle(image, (det.x_min, max(0, det.y_min - 24)), (det.x_min + min(360, 12 * len(label)), det.y_min), color, -1)
            cv2.putText(
                image,
                label,
                (det.x_min + 4, max(14, det.y_min - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
    return image

\
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    score: float = 0.0
    text: str = ""
    qr_text: str = ""
    quality: float = 0.0

    @property
    def width(self) -> int:
        return max(0, self.x_max - self.x_min)

    @property
    def height(self) -> int:
        return max(0, self.y_max - self.y_min)

    @property
    def area(self) -> int:
        return self.width * self.height

    def crop(self, frame: np.ndarray, pad: int = 6) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = max(self.x_min - pad, 0)
        y1 = max(self.y_min - pad, 0)
        x2 = min(self.x_max + pad, w)
        y2 = min(self.y_max + pad, h)
        return frame[y1:y2, x1:x2]


def detect_price_tag_candidates(
    frame_bgr: np.ndarray,
    min_area: int = 1200,
    max_candidates: int = 80,
    sensitivity: float = 1.0,
) -> list[Detection]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    boxes: list[tuple[int, int, int, int, float]] = []
    boxes.extend(_detect_text_dense_regions(gray, min_area=min_area, sensitivity=sensitivity))
    boxes.extend(_detect_light_rectangles(gray, min_area=min_area, sensitivity=sensitivity))
    boxes.extend(_detect_colored_labels(frame_bgr, min_area=min_area, sensitivity=sensitivity))

    merged = _merge_boxes(boxes, iou_threshold=0.22)
    detections: list[Detection] = []

    for x1, y1, x2, y2, raw_score in merged:
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        area = bw * bh
        aspect = bw / max(bh, 1)

        if area < min_area:
            continue
        if aspect < 0.35 or aspect > 8.5:
            continue
        if bw > w * 0.95 or bh > h * 0.65:
            continue

        score = min(1.0, raw_score + area / (w * h * 0.06))
        detections.append(Detection(x1, y1, x2, y2, score=round(score, 3)))

    detections.sort(key=lambda d: (d.score, d.area), reverse=True)
    return detections[:max_candidates]


def _detect_text_dense_regions(gray: np.ndarray, min_area: int, sensitivity: float) -> list[tuple[int, int, int, int, float]]:
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=-1)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=-1)
    grad = cv2.addWeighted(cv2.convertScaleAbs(grad_x), 0.75, cv2.convertScaleAbs(grad_y), 0.25, 0)

    kx = int(15 + 8 * sensitivity)
    ky = int(4 + 3 * sensitivity)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(kx, 5), max(ky, 3)))
    closed = cv2.morphologyEx(grad, cv2.MORPH_CLOSE, kernel)

    _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.morphologyEx(
        thresh,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17, 7)),
        iterations=2,
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    boxes = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area:
            continue

        aspect = bw / max(bh, 1)
        if aspect < 0.45 or aspect > 8.0:
            continue

        pad_x = int(bw * 0.22)
        pad_y = int(bh * 0.45)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        boxes.append((x1, y1, x2, y2, 0.42))

    return boxes


def _detect_light_rectangles(gray: np.ndarray, min_area: int, sensitivity: float) -> list[tuple[int, int, int, int, float]]:
    h, w = gray.shape[:2]
    threshold_value = int(max(145, 205 - 25 * sensitivity))
    _, light = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7)), iterations=2)

    contours, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area:
            continue
        aspect = bw / max(bh, 1)
        if 0.45 <= aspect <= 6.5 and bw < w * 0.55 and bh < h * 0.40:
            boxes.append((x, y, x + bw, y + bh, 0.35))

    return boxes


def _detect_colored_labels(frame_bgr: np.ndarray, min_area: int, sensitivity: float) -> list[tuple[int, int, int, int, float]]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]

    # Захватывает насыщенные промо-ценники: желтые, красные, синие, зеленые.
    sat_min = int(max(35, 80 - 25 * sensitivity))
    val_min = int(max(80, 120 - 20 * sensitivity))
    mask = cv2.inRange(hsv, (0, sat_min, val_min), (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)), iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area:
            continue
        aspect = bw / max(bh, 1)
        if 0.45 <= aspect <= 6.5 and bw < w * 0.55 and bh < h * 0.40:
            boxes.append((x, y, x + bw, y + bh, 0.30))

    return boxes


def _merge_boxes(
    boxes: list[tuple[int, int, int, int, float]],
    iou_threshold: float = 0.25,
) -> list[tuple[int, int, int, int, float]]:
    result: list[tuple[int, int, int, int, float]] = []

    for box in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        merged = False
        for i, existing in enumerate(result):
            if _iou(box[:4], existing[:4]) > iou_threshold or _is_close(box[:4], existing[:4]):
                x1 = min(box[0], existing[0])
                y1 = min(box[1], existing[1])
                x2 = max(box[2], existing[2])
                y2 = max(box[3], existing[3])
                score = max(box[4], existing[4])
                result[i] = (x1, y1, x2, y2, score)
                merged = True
                break
        if not merged:
            result.append(box)

    return result


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _is_close(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    acx, acy = (ax1 + ax2) / 2, (ay1 + ay2) / 2
    bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2
    aw, ah = ax2 - ax1, ay2 - ay1
    bw, bh = bx2 - bx1, by2 - by1
    return abs(acx - bcx) < max(aw, bw) * 0.32 and abs(acy - bcy) < max(ah, bh) * 0.32

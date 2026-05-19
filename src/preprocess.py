\
from __future__ import annotations

import cv2
import numpy as np


def resize_for_processing(frame_bgr: np.ndarray, max_width: int = 1600) -> tuple[np.ndarray, float]:
    h, w = frame_bgr.shape[:2]
    if w <= max_width:
        return frame_bgr.copy(), 1.0

    scale = max_width / float(w)
    resized = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def enhance_frame(frame_bgr: np.ndarray, mode: str = "balanced") -> np.ndarray:
    if mode == "none":
        return frame_bgr.copy()

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clip = 2.0 if mode == "balanced" else 3.0
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l2 = clahe.apply(l)

    lab2 = cv2.merge([l2, a, b])
    enhanced = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    if mode in {"balanced", "strong"}:
        denoised = cv2.bilateralFilter(enhanced, d=5, sigmaColor=45, sigmaSpace=45)
    else:
        denoised = enhanced

    blur = cv2.GaussianBlur(denoised, (0, 0), 1.0)
    weight = 1.35 if mode == "balanced" else 1.55
    sharp = cv2.addWeighted(denoised, weight, blur, -(weight - 1), 0)
    return sharp


def crop_quality_score(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    h, w = gray.shape[:2]
    size_score = min((h * w) / 30000.0, 1.0)
    return round(min(sharpness / 500.0, 2.0) + min(contrast / 80.0, 1.5) + size_score, 3)

from functools import lru_cache
from typing import Any

import cv2
import numpy as np


@lru_cache(maxsize=1)
def get_ocr() -> Any:
    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        raise RuntimeError(
            "PaddleOCR не импортируется. На Windows обычно помогает: "
            "python -m pip install --upgrade pip setuptools wheel && "
            "python -m pip install -r requirements.txt. "
            f"Исходная ошибка: {exc}"
        ) from exc

    return PaddleOCR(use_angle_cls=True, lang="ru", show_log=False)


def recognize_text(image_bgr: np.ndarray) -> str:
    """OCR для одного crop. Пробует несколько вариантов предобработки и склеивает уверенные строки."""
    if image_bgr.size == 0:
        return ""

    ocr = get_ocr()
    variants = _crop_variants(image_bgr)
    best_lines: list[str] = []
    best_score = -1.0

    for image in variants:
        try:
            result = ocr.ocr(image, cls=True)
        except Exception:
            continue

        lines: list[str] = []
        score = 0.0
        count = 0

        if not result:
            continue

        for page in result:
            if not page:
                continue
            for item in page:
                try:
                    text = str(item[1][0]).strip()
                    conf = float(item[1][1])
                except Exception:
                    continue
                if text and conf >= 0.28:
                    lines.append(text)
                    score += conf * max(len(text), 1)
                    count += 1

        if count and score > best_score:
            best_score = score
            best_lines = lines

    return "\n".join(_dedupe_lines(best_lines))


def recognize_text_boxes(image_bgr: np.ndarray) -> list[dict]:
    """OCR всего кадра. Возвращает bbox + текст. Используется как более точный источник кандидатов."""
    if image_bgr.size == 0:
        return []

    ocr = get_ocr()
    prepared, scale = _prepare_frame_for_ocr(image_bgr)

    try:
        result = ocr.ocr(prepared, cls=True)
    except Exception:
        return []

    items: list[dict] = []
    if not result:
        return items

    inv = 1.0 / scale

    for page in result:
        if not page:
            continue
        for item in page:
            try:
                points = item[0]
                text = str(item[1][0]).strip()
                conf = float(item[1][1])
            except Exception:
                continue

            if not text or conf < 0.25:
                continue

            xs = [int(p[0] * inv) for p in points]
            ys = [int(p[1] * inv) for p in points]
            x1, y1, x2, y2 = max(min(xs), 0), max(min(ys), 0), max(xs), max(ys)

            if x2 <= x1 or y2 <= y1:
                continue

            items.append(
                {
                    "text": text,
                    "conf": conf,
                    "x_min": x1,
                    "y_min": y1,
                    "x_max": x2,
                    "y_max": y2,
                    "cx": (x1 + x2) / 2,
                    "cy": (y1 + y2) / 2,
                    "height": y2 - y1,
                    "width": x2 - x1,
                }
            )

    return items


def _crop_variants(image_bgr: np.ndarray) -> list[np.ndarray]:
    h, w = image_bgr.shape[:2]
    scale = 1.0
    if max(h, w) < 700:
        scale = 2.4
    elif max(h, w) < 1100:
        scale = 1.7

    base = image_bgr
    if scale != 1.0:
        base = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 45, 45)

    eq = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    variants = [
        base,
        cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR),
    ]

    # Бинаризация иногда помогает мелким ценам, иногда вредит, поэтому она отдельным вариантом.
    try:
        thr = cv2.adaptiveThreshold(
            clahe,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            9,
        )
        variants.append(cv2.cvtColor(thr, cv2.COLOR_GRAY2BGR))
    except Exception:
        pass

    return variants


def _prepare_frame_for_ocr(image_bgr: np.ndarray, max_width: int = 2200) -> tuple[np.ndarray, float]:
    h, w = image_bgr.shape[:2]
    scale = 1.0
    if w > max_width:
        scale = max_width / float(w)
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    elif w < 1400:
        scale = 1400 / float(w)
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    return image_bgr, scale


def _dedupe_lines(lines: list[str]) -> list[str]:
    seen = set()
    out = []
    for line in lines:
        key = "".join(ch.lower() for ch in line if ch.isalnum())
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out

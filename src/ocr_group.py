from __future__ import annotations

import re
from dataclasses import dataclass

from src.detect import Detection


PRICE_HINT_RE = re.compile(r"(?<!\d)\d{1,5}[\s,.]\d{2}(?!\d)|руб|₽", re.IGNORECASE)
SKU_HINT_RE = re.compile(r"арт|артикул|sku|код\s*товара|\d{8,14}", re.IGNORECASE)


@dataclass
class OcrGroup:
    detection: Detection
    text: str
    mean_conf: float
    has_price_hint: bool
    has_sku_hint: bool


def group_ocr_boxes_to_tags(items: list[dict], image_shape: tuple[int, int, int]) -> list[OcrGroup]:
    """Группирует OCR-строки вокруг ценовых/SKU-якорей в кандидаты ценников.

    Это помогает не OCR-ить случайные большие контуры полки, а работать с реальными
    текстовыми блоками, которые PaddleOCR уже нашел на кадре.
    """
    if not items:
        return []

    h, w = image_shape[:2]
    groups: list[OcrGroup] = []

    seeds = [it for it in items if _is_seed(it["text"])]
    if not seeds:
        return []

    used_keys: set[tuple[int, int, int, int]] = set()

    for seed in seeds:
        sx1, sy1, sx2, sy2 = seed["x_min"], seed["y_min"], seed["x_max"], seed["y_max"]
        seed_h = max(seed["height"], 16)

        # Ценник обычно компактный: цена + название + артикул/QR рядом.
        exp_x = max(220, int(seed["width"] * 5.0))
        exp_y_top = max(120, int(seed_h * 5.0))
        exp_y_bottom = max(130, int(seed_h * 6.0))

        rx1 = max(0, sx1 - exp_x)
        ry1 = max(0, sy1 - exp_y_top)
        rx2 = min(w, sx2 + exp_x)
        ry2 = min(h, sy2 + exp_y_bottom)

        members = []
        for item in items:
            cx, cy = item["cx"], item["cy"]
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                # Не даем группе разрастаться на всю полку.
                if abs(cy - seed["cy"]) <= max(240, seed_h * 8):
                    members.append(item)

        if not members:
            continue

        x1 = max(0, min(m["x_min"] for m in members) - 12)
        y1 = max(0, min(m["y_min"] for m in members) - 12)
        x2 = min(w, max(m["x_max"] for m in members) + 12)
        y2 = min(h, max(m["y_max"] for m in members) + 12)

        if (x2 - x1) * (y2 - y1) < 700:
            continue
        if x2 - x1 > w * 0.65 or y2 - y1 > h * 0.45:
            continue

        key = _quant_key(x1, y1, x2, y2)
        if key in used_keys:
            continue
        used_keys.add(key)

        members_sorted = sorted(members, key=lambda m: (m["y_min"], m["x_min"]))
        text = "\n".join(m["text"] for m in members_sorted)
        conf = sum(float(m["conf"]) for m in members_sorted) / max(len(members_sorted), 1)
        has_price = bool(PRICE_HINT_RE.search(text))
        has_sku = bool(SKU_HINT_RE.search(text))

        det = Detection(x1, y1, x2, y2, score=min(1.0, 0.55 + conf * 0.35))
        det.text = text

        groups.append(
            OcrGroup(
                detection=det,
                text=text,
                mean_conf=conf,
                has_price_hint=has_price,
                has_sku_hint=has_sku,
            )
        )

    groups = _nms_groups(groups)
    return groups[:80]


def _is_seed(text: str) -> bool:
    low = text.lower()
    if PRICE_HINT_RE.search(low):
        return True
    if SKU_HINT_RE.search(low):
        return True
    # Часто цена OCR-ится как "999" без копеек. Берем только крупные числовые токены.
    digits = re.sub(r"\D", "", text)
    return len(digits) >= 3 and len(digits) <= 14


def _quant_key(x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    q = 24
    return (x1 // q, y1 // q, x2 // q, y2 // q)


def _nms_groups(groups: list[OcrGroup]) -> list[OcrGroup]:
    result: list[OcrGroup] = []
    for group in sorted(groups, key=lambda g: (g.has_price_hint, g.has_sku_hint, g.mean_conf), reverse=True):
        box = (group.detection.x_min, group.detection.y_min, group.detection.x_max, group.detection.y_max)
        duplicate = False
        for kept in result:
            kept_box = (kept.detection.x_min, kept.detection.y_min, kept.detection.x_max, kept.detection.y_max)
            if _iou(box, kept_box) > 0.35:
                duplicate = True
                break
        if not duplicate:
            result.append(group)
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

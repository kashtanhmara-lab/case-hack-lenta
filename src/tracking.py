\
from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher

from src.detect import Detection


@dataclass
class TrackedTag:
    row: dict[str, str]
    best_score: float
    detections_count: int = 1
    text: str = ""
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


def deduplicate_rows(items: list[tuple[dict[str, str], Detection, str]]) -> list[dict[str, str]]:
    tracks: list[TrackedTag] = []

    for row, det, text in items:
        box = (int(row["x_min"]), int(row["y_min"]), int(row["x_max"]), int(row["y_max"]))
        matched = None

        for track in tracks:
            if same_tag(track, row, box, text):
                matched = track
                break

        score = filled_fields_score(row) + det.score + det.quality * 0.2

        if matched is None:
            row["additional_info"] = append_meta(row.get("additional_info", ""), det.quality, 1)
            tracks.append(TrackedTag(row=row, best_score=score, text=text, boxes=[box]))
        else:
            matched.detections_count += 1
            matched.boxes.append(box)
            if score > matched.best_score:
                merged = merge_rows(row, matched.row)
                matched.row = merged
                matched.best_score = score
                matched.text = text
            else:
                matched.row = merge_rows(matched.row, row)

            matched.row["additional_info"] = append_meta(
                strip_meta(matched.row.get("additional_info", "")),
                det.quality,
                matched.detections_count,
            )

    return [track.row for track in tracks]


def same_tag(track: TrackedTag, row: dict[str, str], box: tuple[int, int, int, int], text: str) -> bool:
    for key in ["barcode", "qr_code_barcode", "id_sku"]:
        if row.get(key) and track.row.get(key) and row[key] == track.row[key]:
            return True

    if track.text and text:
        sim = SequenceMatcher(None, normalize_for_match(track.text), normalize_for_match(text)).ratio()
        if sim > 0.74:
            return True

    if track.boxes:
        last = track.boxes[-1]
        if center_distance(last, box) < 70 and box_iou(last, box) > 0.12:
            return True

    return False


def normalize_for_match(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum())


def center_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def filled_fields_score(row: dict[str, str]) -> float:
    useful = [
        "product_name", "price_default", "price_card", "price_discount", "barcode",
        "id_sku", "print_datetime", "qr_code_barcode", "price1_qr", "action_code_qr",
    ]
    return float(sum(1 for key in useful if row.get(key)))


def merge_rows(primary: dict[str, str], secondary: dict[str, str]) -> dict[str, str]:
    merged = dict(primary)
    for key, value in secondary.items():
        if not merged.get(key) and value:
            merged[key] = value
    return merged


def strip_meta(text: str) -> str:
    parts = [p.strip() for p in text.split("|") if p.strip()]
    return " | ".join(p for p in parts if not p.startswith("quality=") and not p.startswith("seen="))


def append_meta(text: str, quality: float, seen: int) -> str:
    base = strip_meta(text)
    meta = f"quality={quality:.2f} | seen={seen}"
    return f"{base} | {meta}" if base else meta

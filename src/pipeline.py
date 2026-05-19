from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from src.detect import Detection, detect_price_tag_candidates
from src.export import rows_to_dataframe
from src.ocr import recognize_text, recognize_text_boxes
from src.ocr_group import group_ocr_boxes_to_tags
from src.parse import estimate_color, is_meaningful_row, parse_qr_fields, parse_text_fields
from src.preprocess import crop_quality_score, enhance_frame, resize_for_processing
from src.qr import decode_qr
from src.tracking import deduplicate_rows
from src.video import get_estimated_sample_count, iter_video_frames


@dataclass
class FrameResult:
    timestamp_ms: int
    frame_bgr: object
    detections: list[Detection]
    raw_candidates: int = 0


@dataclass
class PipelineResult:
    dataframe: pd.DataFrame
    frame_results: list[FrameResult]
    errors: list[str]
    raw_detections_count: int
    raw_candidates_count: int


ProgressCallback = Callable[[int, int, str], None]


def run_pipeline(
    video_path: Path,
    original_filename: str,
    sample_fps: float = 1.0,
    max_frames: int | None = 250,
    min_area: int = 1200,
    max_candidates_per_frame: int = 80,
    sensitivity: float = 1.0,
    preprocess_mode: str = "balanced",
    use_frame_ocr: bool = True,
    strict_export: bool = True,
    allow_weak_product_rows: bool = False,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    total = get_estimated_sample_count(video_path, sample_fps, max_frames)
    errors: list[str] = []
    raw_items: list[tuple[dict[str, str], Detection, str]] = []
    frame_results: list[FrameResult] = []
    raw_candidates_count = 0
    ocr_failed_reported = False

    for done, frame in enumerate(iter_video_frames(video_path, sample_fps, max_frames), start=1):
        if on_progress:
            on_progress(done, total, f"Кадр {done}/{total}, timestamp={frame.timestamp_ms} ms")

        resized, scale = resize_for_processing(frame.frame_bgr)
        enhanced = enhance_frame(resized, mode=preprocess_mode)
        frame_debug_detections: list[Detection] = []

        # 1) Основной новый путь: OCR всего кадра -> группировка текстовых блоков в ценники.
        if use_frame_ocr:
            try:
                ocr_items = recognize_text_boxes(enhanced)
                ocr_groups = group_ocr_boxes_to_tags(ocr_items, enhanced.shape)
                raw_candidates_count += len(ocr_groups)
                for group in ocr_groups:
                    det = group.detection
                    det.quality = group.mean_conf * 5.0
                    crop = det.crop(enhanced)
                    row = parse_text_fields(group.text, original_filename)
                    row["color"] = estimate_color(crop)
                    row["frame_timestamp"] = str(frame.timestamp_ms)

                    inv = 1.0 / scale
                    row["x_min"] = str(int(det.x_min * inv))
                    row["y_min"] = str(int(det.y_min * inv))
                    row["x_max"] = str(int(det.x_max * inv))
                    row["y_max"] = str(int(det.y_max * inv))

                    qr_text = ""
                    try:
                        qr_text = decode_qr(crop)
                    except Exception:
                        qr_text = ""

                    det.qr_text = qr_text
                    row.update(parse_qr_fields(qr_text))

                    frame_debug_detections.append(det)

                    if (not strict_export) or is_meaningful_row(row, allow_weak_product=allow_weak_product_rows):
                        raw_items.append((row, det, group.text + "\n" + qr_text))
            except Exception as exc:
                if not ocr_failed_reported:
                    errors.append(f"Frame OCR warning: {exc}")
                    ocr_failed_reported = True

        # 2) Старый fallback: CV-контуры -> OCR crop. Нужен, если frame OCR пропустил мелкие ценники.
        detections = detect_price_tag_candidates(
            enhanced,
            min_area=min_area,
            max_candidates=max_candidates_per_frame,
            sensitivity=sensitivity,
        )
        raw_candidates_count += len(detections)
        frame_debug_detections.extend(detections)

        for det in detections:
            crop = det.crop(enhanced)
            det.quality = crop_quality_score(crop)

            text = ""
            qr_text = ""

            try:
                qr_text = decode_qr(crop)
            except Exception as exc:
                msg = f"QR warning: {exc}"
                if msg not in errors:
                    errors.append(msg)

            try:
                text = recognize_text(crop)
            except Exception as exc:
                if not ocr_failed_reported:
                    errors.append(f"OCR warning: {exc}")
                    ocr_failed_reported = True
                text = ""

            det.text = text
            det.qr_text = qr_text

            if not text and not qr_text:
                continue

            row = parse_text_fields(text, original_filename)
            row.update(parse_qr_fields(qr_text))
            row["color"] = estimate_color(crop)
            row["frame_timestamp"] = str(frame.timestamp_ms)

            inv = 1.0 / scale
            row["x_min"] = str(int(det.x_min * inv))
            row["y_min"] = str(int(det.y_min * inv))
            row["x_max"] = str(int(det.x_max * inv))
            row["y_max"] = str(int(det.y_max * inv))

            if (not strict_export) or is_meaningful_row(row, allow_weak_product=allow_weak_product_rows):
                raw_items.append((row, det, text + "\n" + qr_text))

        frame_results.append(
            FrameResult(
                frame.timestamp_ms,
                resized,
                frame_debug_detections,
                raw_candidates=len(frame_debug_detections),
            )
        )

    unique_rows = deduplicate_rows(raw_items)
    df = rows_to_dataframe(unique_rows)
    if df.empty:
        df = rows_to_dataframe([])

    return PipelineResult(
        dataframe=df,
        frame_results=frame_results,
        errors=list(dict.fromkeys(errors))[:12],
        raw_detections_count=len(raw_items),
        raw_candidates_count=raw_candidates_count,
    )

\
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoFrame:
    index: int
    timestamp_ms: int
    frame_bgr: np.ndarray


def iter_video_frames(video_path: Path, sample_fps: float, max_frames: int | None = None) -> Iterator[VideoFrame]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 0:
        source_fps = 25.0

    step = max(int(round(source_fps / max(sample_fps, 0.1))), 1)

    frame_index = 0
    yielded = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % step == 0:
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            yield VideoFrame(index=frame_index, timestamp_ms=timestamp_ms, frame_bgr=frame)
            yielded += 1
            if max_frames is not None and yielded >= max_frames:
                break

        frame_index += 1

    cap.release()


def get_estimated_sample_count(video_path: Path, sample_fps: float, max_frames: int | None = None) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return max_frames or 0

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    step = max(int(round(source_fps / max(sample_fps, 0.1))), 1)
    estimated = max(total // step, 1)
    if max_frames is not None:
        estimated = min(estimated, max_frames)
    return estimated

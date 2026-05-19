\
from __future__ import annotations

import hashlib
from pathlib import Path


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem.strip().replace(" ", "_")
    return "".join(ch for ch in stem if ch.isalnum() or ch in "._-") or "video"


def short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8", errors="ignore")).hexdigest()[:10]

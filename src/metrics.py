import pandas as pd

from src.config import IMPORTANT_FIELDS


def dataframe_stats(df: pd.DataFrame) -> dict[str, int | float]:
    if df.empty:
        return {
            "unique_tags": 0,
            "with_product": 0,
            "with_price": 0,
            "with_qr": 0,
            "avg_fill_rate": 0.0,
        }

    important = [col for col in IMPORTANT_FIELDS if col in df.columns]
    fill_rate = float((df[important].astype(str).replace("", pd.NA).notna().sum(axis=1) / max(len(important), 1)).mean())

    return {
        "unique_tags": int(len(df)),
        "with_product": int((df.get("product_name", "").astype(str) != "").sum()) if "product_name" in df else 0,
        "with_price": int(
            (
                (df.get("price_default", "").astype(str) != "")
                | (df.get("price_card", "").astype(str) != "")
                | (df.get("price_discount", "").astype(str) != "")
                | (df.get("price1_qr", "").astype(str) != "")
            ).sum()
        ),
        "with_qr": int((df.get("qr_code_barcode", "").astype(str) != "").sum()) if "qr_code_barcode" in df else 0,
        "avg_fill_rate": round(fill_rate * 100, 1),
    }


def frame_detection_series(frame_results) -> pd.DataFrame:
    rows = []
    for item in frame_results:
        recognized = len([d for d in item.detections if getattr(d, "text", "") or getattr(d, "qr_text", "")])
        rows.append(
            {
                "timestamp_ms": item.timestamp_ms,
                "candidates": getattr(item, "raw_candidates", len(item.detections)),
                "recognized": recognized,
            }
        )
    return pd.DataFrame(rows)

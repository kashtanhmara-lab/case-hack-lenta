\
import pandas as pd

from src.config import CSV_COLUMNS


def rows_to_dataframe(rows: list[dict[str, str]]) -> pd.DataFrame:
    normalized = []
    for row in rows:
        item = {col: row.get(col, "") for col in CSV_COLUMNS}
        normalized.append(item)
    return pd.DataFrame(normalized, columns=CSV_COLUMNS)

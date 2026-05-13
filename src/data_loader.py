from __future__ import annotations

from pathlib import Path
from typing import IO

import pandas as pd

from src.config import FEATURE_COLUMN, TARGET_COLUMN


_TARGET_ALIASES = {
    "final",
    "finalscore",
    "final_score",
    "diemcuoiky",
    "diem_cuoi_ky",
    "cuoiky",
    "cuoi_ky",
    "điểmcuốikỳ",
    "điểm_cuối_kỳ",
}

_FEATURE_ALIASES = {
    "midterm",
    "midtermscore",
    "midterm_score",
    "diemgiuaky",
    "diem_giua_ky",
    "giuaky",
    "giua_ky",
    "điểmgiữakỳ",
    "điểm_giữa_kỳ",
}


def _normalize_column_name(name: object) -> str:
    text = str(name).strip().lower()
    replacements = {
        " ": "_",
        "-": "_",
        ".": "_",
        "__": "_",
        "ỳ": "y",
        "ý": "y",
        "ỹ": "y",
        "ỵ": "y",
        "ỷ": "y",
        "ì": "i",
        "í": "i",
        "ĩ": "i",
        "ị": "i",
        "ỉ": "i",
        "à": "a",
        "á": "a",
        "ã": "a",
        "ạ": "a",
        "ả": "a",
        "â": "a",
        "ầ": "a",
        "ấ": "a",
        "ẫ": "a",
        "ậ": "a",
        "ẩ": "a",
        "ă": "a",
        "ằ": "a",
        "ắ": "a",
        "ẵ": "a",
        "ặ": "a",
        "ẳ": "a",
        "è": "e",
        "é": "e",
        "ẽ": "e",
        "ẹ": "e",
        "ẻ": "e",
        "ê": "e",
        "ề": "e",
        "ế": "e",
        "ễ": "e",
        "ệ": "e",
        "ể": "e",
        "ò": "o",
        "ó": "o",
        "õ": "o",
        "ọ": "o",
        "ỏ": "o",
        "ô": "o",
        "ồ": "o",
        "ố": "o",
        "ỗ": "o",
        "ộ": "o",
        "ổ": "o",
        "ơ": "o",
        "ờ": "o",
        "ớ": "o",
        "ỡ": "o",
        "ợ": "o",
        "ở": "o",
        "ù": "u",
        "ú": "u",
        "ũ": "u",
        "ụ": "u",
        "ủ": "u",
        "ư": "u",
        "ừ": "u",
        "ứ": "u",
        "ữ": "u",
        "ự": "u",
        "ử": "u",
        "đ": "d",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.strip("_")


def _find_column(columns: list[str], aliases: set[str], fallback_index: int | None = None) -> str:
    normalized = {_normalize_column_name(col): col for col in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    if fallback_index is not None and 0 <= fallback_index < len(columns):
        return columns[fallback_index]
    raise ValueError(f"Không tìm thấy cột phù hợp trong các cột: {columns}")


def load_score_data(path_or_buffer: str | Path | IO[bytes]) -> pd.DataFrame:
    """Load score dataset and return a clean DataFrame with columns: midterm, final."""
    df = pd.read_excel(path_or_buffer)
    if df.empty:
        raise ValueError("File dữ liệu rỗng.")

    columns = list(df.columns)
    target_col = _find_column(columns, _TARGET_ALIASES, fallback_index=0)
    feature_col = _find_column(columns, _FEATURE_ALIASES, fallback_index=1 if len(columns) > 1 else None)

    clean_df = df[[feature_col, target_col]].copy()
    clean_df.columns = [FEATURE_COLUMN, TARGET_COLUMN]
    clean_df[FEATURE_COLUMN] = pd.to_numeric(clean_df[FEATURE_COLUMN], errors="coerce")
    clean_df[TARGET_COLUMN] = pd.to_numeric(clean_df[TARGET_COLUMN], errors="coerce")
    clean_df = clean_df.dropna().reset_index(drop=True)

    if clean_df.empty:
        raise ValueError("Không có dòng dữ liệu hợp lệ sau khi làm sạch.")

    return clean_df

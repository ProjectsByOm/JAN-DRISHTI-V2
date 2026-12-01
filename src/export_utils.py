"""Helpers for exporting untrusted dashboard text safely to spreadsheets."""

import pandas as pd


_FORMULA_PREFIXES = ("=", "+", "-", "@")
_LEADING_CONTROLS = ("\t", "\r", "\n")


def _safe_spreadsheet_cell(value: object) -> object:
    """Neutralize formula-like strings while preserving actual numeric cells."""
    if not isinstance(value, str) or not value:
        return value

    probe = value.lstrip(" \t\r\n\x00\ufeff\v\f")
    if value.startswith(_LEADING_CONTROLS) or probe.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def to_safe_csv_bytes(frame: pd.DataFrame, *, index: bool = False) -> bytes:
    """Serialize a CSV with spreadsheet formula injection mitigations."""
    safe_frame = frame.copy()
    for column in safe_frame.columns:
        if pd.api.types.is_object_dtype(safe_frame[column].dtype) or pd.api.types.is_string_dtype(
            safe_frame[column].dtype
        ):
            safe_frame[column] = safe_frame[column].map(_safe_spreadsheet_cell)
    return safe_frame.to_csv(index=index).encode("utf-8-sig")

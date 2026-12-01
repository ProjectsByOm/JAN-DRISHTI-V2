
"""Normalize raw complaint CSV records and apply editable service taxonomy mappings."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.taxonomy import apply_taxonomy_mapping


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "complaints.csv"
OUTPUT_FILE = BASE_DIR / "data" / "cleaned_complaints.csv"


def clean_text(text: object) -> str:
    """Lowercase and collapse whitespace in complaint text."""
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _assign_unique_complaint_ids(df: pd.DataFrame) -> pd.Series:
    """Populate missing complaint IDs and validate uniqueness."""
    if "complaint_id" not in df.columns:
        return pd.Series([f"COMPLAINT-{index:06d}" for index in range(1, len(df) + 1)], index=df.index)

    missing_ids = df["complaint_id"].isna() | df["complaint_id"].astype(str).str.strip().eq("")
    if missing_ids.any():
        existing_ids = set(df.loc[~missing_ids, "complaint_id"].astype(str).str.strip())
        generated_ids: list[str] = []
        candidate = 1
        for _ in range(int(missing_ids.sum())):
            generated_id = f"COMPLAINT-{candidate:06d}"
            while generated_id in existing_ids:
                candidate += 1
                generated_id = f"COMPLAINT-{candidate:06d}"
            generated_ids.append(generated_id)
            existing_ids.add(generated_id)
            candidate += 1
        df.loc[missing_ids, "complaint_id"] = generated_ids

    ids = df["complaint_id"].astype(str).str.strip()
    duplicate_ids = ids.duplicated(keep=False)
    if duplicate_ids.any():
        examples = ids.loc[duplicate_ids].unique()[:5].tolist()
        raise ValueError("Complaint IDs must be unique. Duplicate ID examples: " + ", ".join(examples))
    return ids


def preprocess_data(
    input_file: str | Path | None = None,
    output_file: str | Path | None = None,
) -> pd.DataFrame:
    """Clean complaint records, normalize fields, and write cleaned CSV output."""
    print("JAN-DRISHTI PREPROCESSING STARTED")

    source_file = Path(input_file) if input_file is not None else INPUT_FILE
    target_file = Path(output_file) if output_file is not None else OUTPUT_FILE
    if not source_file.exists():
        raise FileNotFoundError(f"Dataset not found: {source_file}")

    df = pd.read_csv(source_file)
    if "description" not in df.columns:
        raise ValueError("Dataset is missing required column: description")

    df["complaint_id"] = _assign_unique_complaint_ids(df)
    df["description_clean"] = df["description"].apply(clean_text)

    for column in ("department", "category", "district", "locality"):
        if column not in df.columns:
            df[column] = "Unknown"
        df[column] = df[column].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    df = apply_taxonomy_mapping(df)

    if "registered_at" not in df.columns:
        df["registered_at"] = pd.NaT
    df["registered_at"] = pd.to_datetime(df["registered_at"], errors="coerce")

    if "status" not in df.columns:
        df["status"] = "Unknown"
    df["status"] = df["status"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    if "reopened" not in df.columns:
        df["reopened"] = 0
    df["reopened"] = (
        df["reopened"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["1", "1.0", "true", "yes", "y"])
        .astype(int)
    )

    target_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_file, index=False, encoding="utf-8-sig")

    print("\nPREPROCESSING COMPLETED")
    print("Total complaints:", len(df))
    print("Cleaned descriptions:", df["description_clean"].ne("").sum())
    print("Missing descriptions:", df["description_clean"].eq("").sum())
    print("Output file:", target_file)
    return df


if __name__ == "__main__":
    preprocess_data()

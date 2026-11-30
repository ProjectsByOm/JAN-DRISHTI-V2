
import re
from pathlib import Path

import pandas as pd

from src.taxonomy import apply_taxonomy_mapping


# Find the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Define input and output CSV files
INPUT_FILE = BASE_DIR / "data" / "complaints.csv"
OUTPUT_FILE = BASE_DIR / "data" / "cleaned_complaints.csv"


# Function to clean complaint text
def clean_text(text):

    # Handle missing descriptions
    if pd.isna(text):
        return ""

    # Convert text into a string and remove outer spaces
    text = str(text).strip()

    text = text.lower()

    text = re.sub(r"\s+", " ", text)

    return text


# Main preprocessing function
def preprocess_data():

    print("JAN-DRISHTI PREPROCESSING STARTED")

    # Check whether the input file exists
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    # Read complaints from CSV
    df = pd.read_csv(INPUT_FILE)

    if "description" not in df.columns:
        raise ValueError("Dataset is missing required column: description")

    if "complaint_id" not in df.columns:
        df["complaint_id"] = [
            f"COMPLAINT-{index:06d}"
            for index in range(1, len(df) + 1)
        ]
    else:
        missing_ids = df["complaint_id"].isna() | df["complaint_id"].astype(str).str.strip().eq("")
        existing_ids = set(
            df.loc[~missing_ids, "complaint_id"].astype(str).str.strip()
        )
        generated_ids = []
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

    df["complaint_id"] = df["complaint_id"].astype(str).str.strip()
    duplicate_ids = df["complaint_id"].duplicated(keep=False)
    if duplicate_ids.any():
        examples = df.loc[duplicate_ids, "complaint_id"].astype(str).unique()[:5].tolist()
        raise ValueError(
            "Complaint IDs must be unique. Duplicate ID examples: "
            + ", ".join(examples)
        )

    # Create a cleaned version of complaint descriptions
    df["description_clean"] = (
        df["description"].apply(clean_text)
    )

    for column in ["department", "category", "district", "locality"]:
        if column not in df.columns:
            df[column] = "Unknown"
        df[column] = (
            df[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )

    df = apply_taxonomy_mapping(df)

    if "registered_at" not in df.columns:
        df["registered_at"] = pd.NaT
    df["registered_at"] = pd.to_datetime(
        df["registered_at"],
        errors="coerce"
    )

    if "status" not in df.columns:
        df["status"] = "Unknown"
    df["status"] = (
        df["status"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    )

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

    # Save the cleaned dataset
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPREPROCESSING COMPLETED")
    print("Total complaints:", len(df))
    print("Cleaned descriptions:", df["description_clean"].ne("").sum())
    print("Missing descriptions:", df["description_clean"].eq("").sum())
    print("Output file:", OUTPUT_FILE)


# Execute the function when this file runs directly
if __name__ == "__main__":
    preprocess_data()

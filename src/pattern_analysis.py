"""Use Gemini to add explanations and recommended actions to detected patterns."""

from pathlib import Path
import os

import pandas as pd

from src.ai_engine import analyze_pattern


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "recurring_patterns.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "analyzed_patterns.csv"
COMPLAINTS_FILE = PROJECT_ROOT / "data" / "cleaned_complaints.csv"
MEMBERSHIP_FILE = PROJECT_ROOT / "data" / "complaint_patterns.csv"

REQUIRED_COLUMNS = {
    "pattern_id",
    "department",
    "category",
    "district",
    "locality",
    "total_complaints",
    "open_count",
    "reopened_count",
    "reopened_rate",
    "first_seen",
    "last_seen",
    "similarity_score",
}
ANALYSIS_COLUMNS = [
    "pattern_summary",
    "possible_causes",
    "evidence",
    "recommended_action",
    "confidence",
]


def representative_examples(
    pattern_id: str,
    memberships: pd.DataFrame,
    complaints: pd.DataFrame,
    limit: int = 3,
) -> list[str]:
    """Return up to `limit` unique cleaned complaint excerpts belonging to a pattern."""
    required_membership_columns = {"pattern_id", "complaint_id"}
    missing_membership_columns = required_membership_columns.difference(
        memberships.columns
    )
    if missing_membership_columns:
        raise ValueError(
            "Complaint membership data is missing columns: "
            f"{sorted(missing_membership_columns)}"
        )
    if "complaint_id" not in complaints.columns:
        raise ValueError("Complaint data is missing column: complaint_id")

    text_column = (
        "description_clean"
        if "description_clean" in complaints.columns
        else "description"
    )
    if text_column not in complaints.columns:
        raise ValueError("Complaint data is missing a description column.")

    pattern_members = memberships[
        memberships["pattern_id"].astype(str).eq(str(pattern_id))
    ]
    complaint_ids = set(pattern_members["complaint_id"].astype(str))
    examples = (
        complaints.loc[
            complaints["complaint_id"].astype(str).isin(complaint_ids),
            text_column,
        ]
        .dropna()
        .astype(str)
        .str.strip()
    )
    examples = examples[examples.ne("")].drop_duplicates()
    return examples.head(limit).tolist()


def enrich_patterns(
    patterns: pd.DataFrame,
    memberships: pd.DataFrame,
    complaints: pd.DataFrame,
) -> pd.DataFrame:
    """Attach Gemini pattern analyses to every row of a recurring-patterns DataFrame."""
    missing_columns = REQUIRED_COLUMNS.difference(patterns.columns)
    if missing_columns:
        raise ValueError(
            f"Recurring patterns are missing columns: {sorted(missing_columns)}"
        )

    duplicate_columns = set(ANALYSIS_COLUMNS).intersection(patterns.columns)
    if duplicate_columns:
        raise ValueError(
            f"Input already contains AI analysis columns: {sorted(duplicate_columns)}"
        )

    analyses = [
        analyze_pattern(
            pattern,
            examples=representative_examples(
                pattern["pattern_id"],
                memberships,
                complaints,
            ),
        )
        for pattern in patterns.to_dict(orient="records")
    ]
    analysis_frame = pd.DataFrame(
        analyses,
        index=patterns.index,
        columns=ANALYSIS_COLUMNS,
    )

    return pd.concat([patterns, analysis_frame], axis=1)


def main() -> None:
    """Run batch Gemini enrichment when explicitly authorized via environment flag."""
    if os.getenv("JAN_DRISHTI_ALLOW_BATCH_AI", "").strip().lower() != "true":
        raise SystemExit(
            "Batch analysis sends complaint excerpts to Google Gemini. "
            "After privacy review and authorization, set "
            "JAN_DRISHTI_ALLOW_BATCH_AI=true to continue."
        )

    for path in (INPUT_FILE, MEMBERSHIP_FILE, COMPLAINTS_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required analysis input not found: {path}")

    patterns = pd.read_csv(INPUT_FILE)
    memberships = pd.read_csv(MEMBERSHIP_FILE)
    complaints = pd.read_csv(COMPLAINTS_FILE)
    analyzed_patterns = enrich_patterns(patterns, memberships, complaints)
    analyzed_patterns.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"Analyzed patterns: {len(analyzed_patterns)}")
    print(f"Saved results to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

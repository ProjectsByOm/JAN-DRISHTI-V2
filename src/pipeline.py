"""Single-step automation pipeline: raw CSV -> preprocessing -> pattern detection -> dashboard."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from src.pattern_detector import SIMILARITY_THRESHOLD, detect_patterns
from src.preprocessing import preprocess_data


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def validate_uploaded_csv_size(size_bytes: int, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
    """Reject empty or oversized CSV uploads before reading into memory."""
    if size_bytes <= 0:
        raise ValueError("Uploaded CSV file is empty.")
    if size_bytes > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise ValueError(f"Uploaded CSV exceeds the {limit_mb} MB safety limit.")


def run_pipeline(
    input_csv: str | Path | None = None,
    *,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> dict[str, object]:
    """Run preprocessing and pattern detection end-to-end for a complaints CSV.

    If `input_csv` is provided, it is validated and preprocessed first before
    updating `<data_dir>/complaints.csv`, preventing broken inputs from overwriting
    existing dashboard data.
    """
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    complaints_file = target_dir / "complaints.csv"
    cleaned_file = target_dir / "cleaned_complaints.csv"
    patterns_file = target_dir / "recurring_patterns.csv"
    memberships_file = target_dir / "complaint_patterns.csv"

    source_file = Path(input_csv) if input_csv is not None else complaints_file
    if not source_file.exists():
        raise FileNotFoundError(f"Complaints CSV not found: {source_file}")

    cleaned_df = preprocess_data(input_file=source_file, output_file=cleaned_file)

    if input_csv is not None and source_file.resolve() != complaints_file.resolve():
        shutil.copyfile(source_file, complaints_file)

    patterns_df, memberships_df = detect_patterns(
        input_file=cleaned_file,
        output_file=patterns_file,
        membership_file=memberships_file,
        similarity_threshold=similarity_threshold,
    )

    return {
        "total_complaints": len(cleaned_df),
        "cleaned_descriptions": int(cleaned_df["description_clean"].ne("").sum()),
        "patterns_found": len(patterns_df),
        "pattern_links": len(memberships_df),
        "complaints_file": complaints_file,
        "cleaned_file": cleaned_file,
        "patterns_file": patterns_file,
        "memberships_file": memberships_file,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Automate preprocessing and pattern detection from a complaints CSV."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default=None,
        help="Optional path to a new complaints CSV (defaults to data/complaints.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=SIMILARITY_THRESHOLD,
        help=f"Similarity threshold for clustering (default: {SIMILARITY_THRESHOLD}).",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Launch the Streamlit dashboard automatically after processing.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Streamlit port when using --launch (default: 8501).",
    )
    args = parser.parse_args(argv)

    summary = run_pipeline(
        args.input_csv,
        similarity_threshold=args.threshold,
    )
    print(
        f"Pipeline completed: {summary['total_complaints']} complaints -> "
        f"{summary['patterns_found']} recurring patterns."
    )

    if args.launch:
        app_path = PROJECT_ROOT / "app.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(args.port),
        ]
        return subprocess.call(cmd, cwd=str(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

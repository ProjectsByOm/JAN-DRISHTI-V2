import pandas as pd
import pytest

from src.pipeline import run_pipeline, validate_uploaded_csv_size


def test_run_pipeline_automates_preprocessing_and_pattern_detection(tmp_path):
    source_csv = tmp_path / "incoming.csv"
    data_dir = tmp_path / "data"

    raw = pd.DataFrame(
        [
            {
                "complaint_id": "C-101",
                "description": "Street light not working near main road junction",
                "state": "Karnataka",
                "district": "Bangalore",
                "department": "Electrical",
                "category": "Streetlight",
                "locality": "Ward 1",
                "registered_at": "2026-08-20 10:00:00",
                "status": "Open",
                "reopened": 0,
            },
            {
                "complaint_id": "C-102",
                "description": "Street light not working near main road junction again",
                "state": "Karnataka",
                "district": "Bangalore",
                "department": "Electrical",
                "category": "Streetlight",
                "locality": "Ward 1",
                "registered_at": "2026-08-21 11:00:00",
                "status": "Open",
                "reopened": 1,
            },
        ]
    )
    raw.to_csv(source_csv, index=False)

    summary = run_pipeline(source_csv, data_dir=data_dir)

    assert summary["total_complaints"] == 2
    assert summary["cleaned_descriptions"] == 2
    assert summary["patterns_found"] == 1
    assert summary["pattern_links"] == 2
    assert (data_dir / "complaints.csv").exists()
    assert (data_dir / "cleaned_complaints.csv").exists()
    assert (data_dir / "recurring_patterns.csv").exists()
    assert (data_dir / "complaint_patterns.csv").exists()


def test_run_pipeline_preserves_existing_data_on_invalid_csv(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    existing = pd.DataFrame([{"complaint_id": "KEEP-1", "description": "valid complaint"}])
    existing.to_csv(data_dir / "complaints.csv", index=False)

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"complaint_id": "BAD-1"}]).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="description"):
        run_pipeline(bad_csv, data_dir=data_dir)

    preserved = pd.read_csv(data_dir / "complaints.csv")
    assert preserved["complaint_id"].tolist() == ["KEEP-1"]


def test_validate_uploaded_csv_size_rejects_empty_and_oversized():
    validate_uploaded_csv_size(1024, max_bytes=2048)

    with pytest.raises(ValueError, match="empty"):
        validate_uploaded_csv_size(0, max_bytes=2048)

    with pytest.raises(ValueError, match="limit"):
        validate_uploaded_csv_size(4096, max_bytes=2048)

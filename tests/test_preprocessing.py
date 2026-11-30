import pandas as pd
import pytest

from src import preprocessing


def test_preprocess_handles_realistic_input_without_synthetic_labels(
    tmp_path,
    monkeypatch,
):
    input_file = tmp_path / "complaints.csv"
    output_file = tmp_path / "cleaned.csv"
    raw = pd.DataFrame(
        {
            "description": ["  WATER supply\n is unavailable  ", None],
            "district": [" Demo ", None],
            "reopened": [1.0, None],
        }
    )
    raw.to_csv(input_file, index=False)
    monkeypatch.setattr(preprocessing, "INPUT_FILE", input_file)
    monkeypatch.setattr(preprocessing, "OUTPUT_FILE", output_file)

    preprocessing.preprocess_data()

    cleaned = pd.read_csv(output_file)
    assert cleaned.loc[0, "description_clean"] == "water supply is unavailable"
    assert pd.isna(cleaned.loc[1, "description_clean"])
    assert cleaned.loc[0, "district"] == "Demo"
    assert cleaned.loc[1, "district"] == "Unknown"
    assert cleaned["complaint_id"].is_unique
    assert cleaned["reopened"].tolist() == [1, 0]
    assert "issue_group" not in cleaned.columns
    pd.testing.assert_frame_equal(pd.read_csv(input_file), raw)


def test_preprocess_requires_complaint_description(tmp_path, monkeypatch):
    input_file = tmp_path / "complaints.csv"
    pd.DataFrame({"district": ["Demo"]}).to_csv(input_file, index=False)
    monkeypatch.setattr(preprocessing, "INPUT_FILE", input_file)
    monkeypatch.setattr(preprocessing, "OUTPUT_FILE", tmp_path / "cleaned.csv")

    with pytest.raises(ValueError, match="description"):
        preprocessing.preprocess_data()

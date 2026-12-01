import pandas as pd

from src.pattern_detector import _normalize_description, detect_patterns


def test_detect_patterns_uses_text_and_location_not_issue_group(tmp_path):
    input_file = tmp_path / "cleaned.csv"
    output_file = tmp_path / "patterns.csv"
    membership_file = tmp_path / "membership.csv"
    pd.DataFrame(
        [
            {
                "complaint_id": "C1",
                "description_clean": "water supply has stopped since morning",
                "department": "Water",
                "category": "Water",
                "district": "Demo",
                "locality": "Ward 1",
                "issue_group": "label-one",
                "status": "Open",
                "reopened": 1,
                "registered_at": "2026-01-01",
            },
            {
                "complaint_id": "C2",
                "description_clean": "water supply stopped this morning",
                "department": "Water",
                "category": "Water",
                "district": "Demo",
                "locality": "Ward 1",
                "issue_group": "different-label",
                "status": "Resolved",
                "reopened": 0,
                "registered_at": "2026-01-02",
            },
            {
                "complaint_id": "C3",
                "description_clean": "water supply has stopped since morning",
                "department": "Water",
                "category": "Water",
                "district": "Demo",
                "locality": "Ward 2",
                "issue_group": "label-one",
                "status": "Open",
                "reopened": 0,
                "registered_at": "2026-01-03",
            },
            {
                "complaint_id": "C4",
                "description_clean": "water supply stopped this morning",
                "department": "Water",
                "category": "Water",
                "district": "Demo",
                "locality": "Ward 2",
                "issue_group": "label-one",
                "status": "Closed",
                "reopened": 1,
                "registered_at": "2026-01-04",
            },
            {
                "complaint_id": "C5",
                "description_clean": "please check my pending application",
                "department": "Water",
                "category": "Water",
                "district": "Demo",
                "locality": "Ward 1",
                "issue_group": "label-one",
                "status": "Open",
                "reopened": 0,
                "registered_at": "2026-01-05",
            },
        ]
    ).to_csv(input_file, index=False)

    patterns, memberships = detect_patterns(
        input_file=input_file,
        output_file=output_file,
        membership_file=membership_file,
    )

    assert len(patterns) == 2
    assert patterns["total_complaints"].tolist() == [2, 2]
    assert patterns["pattern_id"].nunique() == 2
    assert "issue_group" not in patterns.columns
    assert set(memberships["complaint_id"]) == {"C1", "C2", "C3", "C4"}
    assert patterns["reopened_count"].tolist() == [1, 1]
    assert patterns["open_count"].tolist() == [1, 1]


def test_detect_patterns_does_not_require_synthetic_label(tmp_path):
    input_file = tmp_path / "cleaned.csv"
    pd.DataFrame(
        [
            {
                "complaint_id": "C1",
                "description_clean": "broken street light near park",
                "department": "Municipal",
                "category": "Streetlight",
                "district": "Demo",
                "locality": "Ward 1",
            },
            {
                "complaint_id": "C2",
                "description_clean": "broken street light near park",
                "department": "Municipal",
                "category": "Streetlight",
                "district": "Demo",
                "locality": "Ward 1",
            },
        ]
    ).to_csv(input_file, index=False)

    patterns, _ = detect_patterns(
        input_file=input_file,
        output_file=tmp_path / "patterns.csv",
        membership_file=tmp_path / "membership.csv",
    )

    assert patterns.loc[0, "total_complaints"] == 2


def test_normalize_description_bridges_common_hindi_terms():
    normalized = _normalize_description("पानी आपूर्ति रुकावट की शिकायत")
    assert "water" in normalized
    assert "supply" in normalized
    assert "interruption" in normalized

    hinglish = _normalize_description("paani leakage aur kachra safai in ward")
    assert "water" in hinglish
    assert "garbage" in hinglish
    assert "cleaning" in hinglish

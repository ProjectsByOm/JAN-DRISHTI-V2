import pandas as pd
import pytest

from src.evaluation import build_synthetic_demo_pairs, evaluate_labeled_pairs
from src.taxonomy import apply_taxonomy_mapping
from src.trend_alerts import build_trend_alerts


def test_trend_alerts_flags_new_and_growing_groups():
    complaints = pd.DataFrame(
        [
            {"complaint_id": "1", "state": "MP", "district": "Bhopal", "department": "Water Supply", "category": "Water", "registered_at": "2026-08-20"},
            {"complaint_id": "2", "state": "MP", "district": "Bhopal", "department": "Water Supply", "category": "Water", "registered_at": "2026-08-25"},
            {"complaint_id": "3", "state": "MP", "district": "Indore", "department": "Electricity", "category": "Power", "registered_at": "2026-07-10"},
            {"complaint_id": "4", "state": "MP", "district": "Indore", "department": "Electricity", "category": "Power", "registered_at": "2026-07-15"},
            {"complaint_id": "5", "state": "MP", "district": "Indore", "department": "Electricity", "category": "Power", "registered_at": "2026-08-18"},
            {"complaint_id": "6", "state": "MP", "district": "Indore", "department": "Electricity", "category": "Power", "registered_at": "2026-08-22"},
            {"complaint_id": "7", "state": "MP", "district": "Indore", "department": "Electricity", "category": "Power", "registered_at": "2026-08-24"},
        ]
    )

    alerts = build_trend_alerts(complaints)
    assert len(alerts) == 2
    reasons = dict(zip(alerts["district"], alerts["alert_reason"]))
    assert reasons["Bhopal"] == "New in recent window"
    assert reasons["Indore"] == "Increased vs previous window"


def test_apply_taxonomy_mapping_retains_source_and_validates(tmp_path):
    mapping_file = tmp_path / "mapping.csv"
    pd.DataFrame(
        [
            {"field": "department", "source_value": "electric power", "canonical_value": "Electricity"},
            {"field": "category", "source_value": "potholes", "canonical_value": "Road"},
        ]
    ).to_csv(mapping_file, index=False)

    complaints = pd.DataFrame(
        [
            {"department": "Electric Power", "category": "Potholes"},
            {"department": "Water Supply", "category": "Water"},
        ]
    )
    mapped = apply_taxonomy_mapping(complaints, mapping_file=mapping_file)
    assert mapped["department"].tolist() == ["Electricity", "Water Supply"]
    assert mapped["department_source"].tolist() == ["Electric Power", "Water Supply"]
    assert mapped["category"].tolist() == ["Road", "Water"]


def test_evaluate_labeled_pairs_computes_metrics_and_rejects_self_pairs():
    memberships = pd.DataFrame(
        [
            {"pattern_id": "PAT-1", "complaint_id": "C1"},
            {"pattern_id": "PAT-1", "complaint_id": "C2"},
            {"pattern_id": "PAT-2", "complaint_id": "C3"},
        ]
    )
    pairs = pd.DataFrame(
        [
            {"complaint_id_a": "C1", "complaint_id_b": "C2", "is_related": "true", "language": "English-English"},
            {"complaint_id_a": "C1", "complaint_id_b": "C3", "is_related": "false", "language": "English-English"},
        ]
    )

    summary, by_language = evaluate_labeled_pairs(memberships, pairs, known_complaint_ids={"C1", "C2", "C3"})
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["f1"] == 1.0
    assert by_language["pairs"].tolist() == [2]

    bad_pairs = pd.DataFrame([{"complaint_id_a": "C1", "complaint_id_b": "C1", "is_related": "true"}])
    with pytest.raises(ValueError, match="itself"):
        evaluate_labeled_pairs(memberships, bad_pairs)


def test_build_synthetic_demo_pairs_supports_context_benchmark_without_issue_group():
    complaints = pd.DataFrame(
        [
            {"complaint_id": "C1", "state": "Karnataka", "district": "Bangalore", "department": "Electrical", "category": "Street Light Not Working", "locality": "Ward 1", "language": "English"},
            {"complaint_id": "C2", "state": "Karnataka", "district": "Bangalore", "department": "Electrical", "category": "Street Light Not Working", "locality": "Ward 1", "language": "English"},
            {"complaint_id": "C3", "state": "Karnataka", "district": "Bangalore", "department": "Solid Waste", "category": "Garbage dump", "locality": "Ward 2", "language": "English"},
        ]
    )
    pairs = build_synthetic_demo_pairs(complaints)
    assert pairs.attrs["source_mode"] == "context_taxonomy_benchmark"
    assert pairs["is_related"].any()
    assert (~pairs["is_related"]).any()
    memberships = pd.DataFrame([{"pattern_id": "PAT-1", "complaint_id": "C1"}, {"pattern_id": "PAT-1", "complaint_id": "C2"}])
    summary, _ = evaluate_labeled_pairs(memberships, pairs, known_complaint_ids={"C1", "C2", "C3"})
    assert summary["f1"] == 1.0

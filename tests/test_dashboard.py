import pandas as pd

from app import add_priority_score
from src.dashboard_utils import filter_records_by_location_and_query, summarize_intervention_metrics
from src.ui.theme import format_percent
from src.views.intelligence import recommendation_action


def test_priority_score_is_bounded_and_uses_visible_components():
    patterns = pd.DataFrame(
        [
            {
                "total_complaints": 80,
                "open_count": 20,
                "reopened_rate": 25,
                "last_seen": pd.Timestamp.now().normalize().strftime("%Y-%m-%d"),
            },
            {
                "total_complaints": 40,
                "open_count": 20,
                "reopened_rate": 50,
                "last_seen": "2020-01-01",
            },
        ]
    )

    scored = add_priority_score(patterns)

    assert scored.loc[0, "priority_score"] == 62.5
    assert scored.loc[1, "priority_score"] < scored.loc[0, "priority_score"]
    assert scored["priority_score"].between(0, 100).all()


def test_summarize_intervention_metrics_handles_empty_and_mixed_records():
    empty = summarize_intervention_metrics([])
    assert empty["tracked_count"] == 0
    assert empty["action_closure_rate"] is None
    assert empty["cause_acceptance_rate"] is None

    summary = summarize_intervention_metrics(
        [
            {
                "decision": "Accepted",
                "status": "Completed",
                "due_date": "2026-11-01",
                "cause_review": "Supported",
            },
            {
                "decision": "Edited",
                "status": "In progress",
                "due_date": "2026-11-15",
                "cause_review": "Needs revision",
            },
            {
                "decision": "Rejected",
                "status": "Proposed",
                "due_date": "2026-12-20",
                "cause_review": "Not reviewed",
            },
        ],
        reference_date="2026-12-01",
    )

    assert summary["tracked_count"] == 3
    assert summary["closed_count"] == 1
    assert summary["overdue_count"] == 1
    assert summary["action_closure_rate"] == 33.3
    assert summary["reviewed_causes_count"] == 2
    assert summary["supported_causes_count"] == 1
    assert summary["cause_acceptance_rate"] == 50.0
    assert summary["accepted_decisions_count"] == 2
    assert summary["decision_acceptance_rate"] == 66.7


def test_filter_records_by_location_and_query():
    records = pd.DataFrame(
        [
            {"complaint_id": "BBMP-1", "state": "Karnataka", "district": "Bangalore", "category": "Streetlight", "description_clean": "light off in ward 1"},
            {"complaint_id": "SYN-1", "state": "Madhya Pradesh", "district": "Bhopal", "category": "Water", "description_clean": "low water pressure"},
            {"complaint_id": "SYN-2", "state": "Madhya Pradesh", "district": "Indore", "category": "Road", "description_clean": "potholes near market"},
        ]
    )

    mp_only = filter_records_by_location_and_query(records, state="Madhya Pradesh")
    assert mp_only["complaint_id"].tolist() == ["SYN-1", "SYN-2"]

    bhopal_water = filter_records_by_location_and_query(
        records,
        state="Madhya Pradesh",
        district="Bhopal",
        query="pressure",
        search_columns=("complaint_id", "category", "description_clean"),
    )
    assert bhopal_water["complaint_id"].tolist() == ["SYN-1"]


def test_theme_and_action_helpers():
    assert format_percent(1, 4) == "25.0%"
    assert format_percent(0, 0) == "0.0%"
    assert "lighting" in recommendation_action("Streetlight").lower() or "streetlight" in recommendation_action("Streetlight").lower()
    assert "streetlight" in recommendation_action("Street Light Not Working").lower()
    assert "sweeping" in recommendation_action("Garbage dump").lower()
    assert "khata" in recommendation_action("Khata Services (Registration, Transfer, Bifurcation and Amalgamation)").lower()
    assert recommendation_action("UnknownCategory") == recommendation_action("Other")

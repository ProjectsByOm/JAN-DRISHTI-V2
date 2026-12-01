from types import SimpleNamespace

import pandas as pd
import pytest

from src import ai_engine
from src.dashboard_utils import summarize_intervention_metrics
from src.intervention_tracker import list_ai_audit, record_ai_audit
from src.service_standards import attach_service_standards
from src.trend_alerts import build_trend_alerts


def test_attach_service_standards_flags_sla_exceedance():
    patterns = pd.DataFrame(
        [
            {
                "pattern_id": "PAT-1",
                "category": "Electricity",
                "first_seen": "2026-08-01",
                "last_seen": "2026-08-10",
                "open_count": 2,
            },
            {
                "pattern_id": "PAT-2",
                "category": "Road",
                "first_seen": "2026-08-01",
                "last_seen": "2026-08-03",
                "open_count": 1,
            },
            {
                "pattern_id": "PAT-3",
                "category": "Garbage dump",
                "first_seen": "2026-08-01",
                "last_seen": "2026-08-05",
                "open_count": 3,
            },
        ]
    )

    enriched = attach_service_standards(patterns)
    assert enriched.loc[0, "sla_days"] == 3
    assert enriched.loc[0, "cluster_span_days"] == 10
    assert enriched.loc[0, "sla_flag"] == "Exceeds reference SLA"
    assert enriched.loc[1, "sla_days"] == 15
    assert enriched.loc[1, "sla_flag"] == "Within reference window"
    assert enriched.loc[2, "sla_days"] == 2
    assert enriched.loc[2, "sla_flag"] == "Exceeds reference SLA"


def test_ai_audit_log_persists_entries_and_blocks_pii(tmp_path):
    db_path = tmp_path / "audit.sqlite3"
    entry = record_ai_audit(
        target_type="pattern",
        target_id="PAT-123",
        model_name="gemini-3.5-flash-lite",
        confidence="Medium",
        redacted_excerpt="Water pressure low in [redacted location]",
        output_summary="Hypothesis: main valve pressure drop.",
        consent_confirmed=True,
        db_path=db_path,
    )
    assert entry["id"] == 1

    rows = list_ai_audit(db_path=db_path)
    assert len(rows) == 1
    assert rows[0]["target_id"] == "PAT-123"

    with pytest.raises(ValueError, match="emails, phones"):
        record_ai_audit(
            target_type="complaint",
            target_id="C-1",
            model_name="gemini-3.5-flash-lite",
            confidence="Low",
            redacted_excerpt="Call 9876543210",
            output_summary="Test",
            consent_confirmed=True,
            db_path=db_path,
        )


def test_transcribe_consented_audio_requires_consent_and_redacts_output(monkeypatch):
    with pytest.raises(ValueError, match="consent"):
        ai_engine.transcribe_consented_audio(b"fake-audio", consent_confirmed=False)

    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                text="Streetlight outage reported; contact 9876543210"
            )
        )
    )
    monkeypatch.setattr(ai_engine, "_get_client", lambda: fake_client)

    transcript = ai_engine.transcribe_consented_audio(b"fake-audio", consent_confirmed=True)
    assert "Streetlight outage reported" in transcript
    assert "9876543210" not in transcript
    assert "[redacted phone]" in transcript


def test_follow_up_repeat_and_detection_span_metrics():
    summary = summarize_intervention_metrics(
        [
            {"decision": "Accepted", "status": "Completed", "follow_up_repeat_count": 0, "cause_review": "Supported"},
            {"decision": "Accepted", "status": "Completed", "follow_up_repeat_count": 2, "cause_review": "Supported"},
        ]
    )
    assert summary["known_follow_up_count"] == 2
    assert summary["avg_follow_up_repeats"] == 1.0

    alerts = build_trend_alerts(
        pd.DataFrame(
            [
                {"complaint_id": "1", "state": "MP", "district": "Bhopal", "department": "Water", "category": "Water", "registered_at": "2026-08-20"},
                {"complaint_id": "2", "state": "MP", "district": "Bhopal", "department": "Water", "category": "Water", "registered_at": "2026-08-25"},
            ]
        )
    )
    assert alerts.loc[0, "detection_span_days"] == 6

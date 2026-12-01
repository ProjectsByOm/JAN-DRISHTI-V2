import pandas as pd
import pytest

from src import ai_engine, pattern_analysis


def _pattern_row():
    return {
        "pattern_id": "PAT-001",
        "department": "Water Supply",
        "category": "Water",
        "district": "Demo District",
        "locality": "Ward 4",
        "total_complaints": 2,
        "open_count": 1,
        "reopened_count": 1,
        "reopened_rate": 50.0,
        "first_seen": "2026-01-01",
        "last_seen": "2026-01-02",
        "similarity_score": 0.9,
    }


def _analysis_result():
    return {
        "pattern_summary": "Repeated water-supply complaints in Ward 4.",
        "possible_causes": "A local supply or distribution issue may be present.",
        "evidence": "Two similar complaints; one remains open.",
        "recommended_action": "Inspect the local distribution network.",
        "confidence": "Medium",
    }


def test_main_writes_analysis_with_examples_without_changing_pattern_input(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("JAN_DRISHTI_ALLOW_BATCH_AI", "true")
    input_file = tmp_path / "recurring_patterns.csv"
    membership_file = tmp_path / "complaint_patterns.csv"
    complaints_file = tmp_path / "cleaned_complaints.csv"
    output_file = tmp_path / "analyzed_patterns.csv"
    pd.DataFrame([_pattern_row()]).to_csv(input_file, index=False)
    pd.DataFrame(
        [
            {"pattern_id": "PAT-001", "complaint_id": "C1"},
            {"pattern_id": "PAT-001", "complaint_id": "C2"},
        ]
    ).to_csv(membership_file, index=False)
    pd.DataFrame(
        [
            {"complaint_id": "C1", "description_clean": "Water is unavailable."},
            {"complaint_id": "C2", "description_clean": "Supply stopped today."},
        ]
    ).to_csv(complaints_file, index=False)

    calls = []

    def fake_analyze(pattern, examples=()):
        calls.append((pattern, examples))
        return _analysis_result()

    monkeypatch.setattr(pattern_analysis, "INPUT_FILE", input_file)
    monkeypatch.setattr(pattern_analysis, "MEMBERSHIP_FILE", membership_file)
    monkeypatch.setattr(pattern_analysis, "COMPLAINTS_FILE", complaints_file)
    monkeypatch.setattr(pattern_analysis, "OUTPUT_FILE", output_file)
    monkeypatch.setattr(pattern_analysis, "analyze_pattern", fake_analyze)

    pattern_analysis.main()

    result = pd.read_csv(output_file)
    assert result.loc[0, "total_complaints"] == 2
    assert result.loc[0, "pattern_summary"] == _analysis_result()["pattern_summary"]
    assert calls[0][1] == ["Water is unavailable.", "Supply stopped today."]
    assert "pattern_summary" not in pd.read_csv(input_file).columns


def test_enrich_patterns_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing columns"):
        pattern_analysis.enrich_patterns(
            pd.DataFrame([{"department": "Water"}]),
            pd.DataFrame(),
            pd.DataFrame(),
        )


def test_representative_examples_uses_pattern_membership():
    memberships = pd.DataFrame(
        [
            {"pattern_id": "PAT-1", "complaint_id": "C1"},
            {"pattern_id": "PAT-2", "complaint_id": "C2"},
        ]
    )
    complaints = pd.DataFrame(
        [
            {"complaint_id": "C1", "description_clean": "Water stopped."},
            {"complaint_id": "C2", "description_clean": "Road damaged."},
        ]
    )

    assert pattern_analysis.representative_examples(
        "PAT-1",
        memberships,
        complaints,
    ) == ["Water stopped."]


def test_analyze_pattern_sends_redacted_examples_and_validates_result(monkeypatch):
    captured_prompts = []
    expected_result = _analysis_result()

    def fake_generate_json(prompt):
        captured_prompts.append(prompt)
        return expected_result

    monkeypatch.setattr(ai_engine, "_generate_json", fake_generate_json)

    result = ai_engine.analyze_pattern(
        _pattern_row(),
        examples=["Email user@example.com or call 98765 43210, ID 123456789012."],
    )

    assert result == expected_result
    assert "Two similar complaints" not in captured_prompts[0]
    assert "user@example.com" not in captured_prompts[0]
    assert "98765 43210" not in captured_prompts[0]
    assert "[redacted email]" in captured_prompts[0]
    assert "[redacted phone]" in captured_prompts[0]
    assert "[redacted number]" in captured_prompts[0]


def test_ai_requests_omit_precise_locations_and_screen_model_output(monkeypatch):
    captured_prompts = []
    result_payload = {
        "pattern_summary": "Contact person@example.org for details.",
        "possible_causes": "A 123456789012 reference may be involved.",
        "evidence": "A resident can be reached at 98765 43210.",
        "recommended_action": "Review the service records.",
        "confidence": "Medium",
    }
    monkeypatch.setattr(
        ai_engine,
        "_generate_json",
        lambda prompt: captured_prompts.append(prompt) or result_payload,
    )

    analysis = ai_engine.analyze_pattern(
        _pattern_row(),
        examples=["The service stopped in Ward 4."],
    )

    prompt = captured_prompts[0]
    assert "Demo District" not in prompt
    assert "Ward 4" not in prompt
    assert "2026-01-01" not in prompt
    assert "[redacted email]" in analysis["pattern_summary"]
    assert "[redacted number]" in analysis["possible_causes"]
    assert "[redacted phone]" in analysis["evidence"]


def test_analyze_pattern_rejects_unexpected_confidence(monkeypatch):
    invalid_result = _analysis_result()
    invalid_result["confidence"] = "Certain"
    monkeypatch.setattr(ai_engine, "_generate_json", lambda prompt: invalid_result)

    with pytest.raises(ValueError, match="invalid confidence"):
        ai_engine.analyze_pattern(_pattern_row())


def test_missing_api_key_is_checked_only_when_analysis_is_requested(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ai_engine, "_client", None)

    with pytest.raises(ValueError, match="API key is missing"):
        ai_engine.analyze_pattern(_pattern_row())


def test_synthesize_systemic_briefing_screens_locations_and_validates_payload(monkeypatch):
    captured_prompts = []
    monkeypatch.setattr(
        ai_engine,
        "_generate_json",
        lambda prompt: captured_prompts.append(prompt)
        or {
            "executive_summary": "Recurring water and garbage clusters require preventive audits.",
            "cross_pattern_bottlenecks": "Delayed field closure across ward contractors.",
            "repeat_prevention_plan": "Deploy 7-day preventive inspections.",
            "sla_escalation_priorities": "Escalate solid waste clusters past 2-day SLA.",
            "verification_metric": "Track 30-day repeat complaint rate.",
            "confidence": "High",
        },
    )

    result = ai_engine.synthesize_systemic_briefing(
        [{**_pattern_row(), "sla_days": 7, "sla_flag": "Exceeds reference SLA"}],
        scope_label="Karnataka",
    )
    assert result["confidence"] == "High"
    assert "Demo District" not in captured_prompts[0]
    assert "Ward 4" not in captured_prompts[0]
    assert "Exceeds reference SLA" in captured_prompts[0]

    with pytest.raises(ValueError, match="At least one"):
        ai_engine.synthesize_systemic_briefing([])

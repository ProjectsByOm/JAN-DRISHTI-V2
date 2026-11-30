import pandas as pd
import pytest

from src.export_utils import to_safe_csv_bytes
from src.intervention_tracker import get_feedback, save_feedback


def test_csv_export_neutralizes_formula_like_text_and_keeps_numeric_values():
    frame = pd.DataFrame(
        {
            "text": ["=1+1", "  @SUM(A1:A2)", "\t=cmd|'/C calc'!A0", "safe text"],
            "number": [-25, 10, 20, 30],
        }
    )

    result = to_safe_csv_bytes(frame).decode("utf-8-sig")

    assert "'=1+1" in result
    assert "'  @SUM(A1:A2)" in result
    assert "'\t=cmd" in result
    assert "safe text" in result
    assert "-25" in result


@pytest.mark.parametrize(
    "note",
    ["Contact person@example.org", "Call 98765 43210", "Reference 123456789012"],
)
def test_feedback_rejects_common_personal_identifiers(note, tmp_path):
    with pytest.raises(ValueError, match="must not contain"):
        save_feedback(
            "PAT-123",
            "Edited",
            "Inspect the service area.",
            officer_action="Inspect the service area.",
            rationale=note,
            db_path=tmp_path / "feedback.sqlite3",
        )


def test_feedback_enforces_limits_and_persists_valid_review(tmp_path):
    database = tmp_path / "feedback.sqlite3"
    with pytest.raises(ValueError, match="2,000 characters"):
        save_feedback("PAT-1", "Accepted", "x" * 2001, db_path=database)

    saved = save_feedback(
        "PAT-1",
        "Edited",
        "Inspect the recurring water supply issue.",
        officer_action="Schedule an inspection and record its findings.",
        rationale="Two complaints remain open for review.",
        db_path=database,
    )

    assert get_feedback("PAT-1", database) == saved

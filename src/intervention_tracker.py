"""Store officer review decisions for proposed hotspot interventions."""

import os
import sqlite3
import re
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = Path(
    os.getenv("JAN_DRISHTI_FEEDBACK_DB") or str(PROJECT_ROOT / "data" / "intervention_feedback.sqlite3")
)
DECISIONS = {"Accepted", "Edited", "Rejected"}
INTERVENTION_STATUSES = {"Proposed", "In progress", "Completed", "Monitoring", "Closed"}
CAUSE_REVIEW_STATUSES = {"Not reviewed", "Supported", "Needs revision", "Unsupported"}
_EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\w)")
_LONG_ID_PATTERN = re.compile(r"(?<!\w)\d{8,}(?!\w)")


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA trusted_schema = OFF")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS intervention_feedback (
            pattern_id TEXT PRIMARY KEY,
            decision TEXT NOT NULL,
            recommended_action TEXT NOT NULL,
            officer_action TEXT NOT NULL,
            rationale TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            owner TEXT NOT NULL DEFAULT '',
            due_date TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'Proposed',
            outcome_notes TEXT NOT NULL DEFAULT '',
            follow_up_repeat_count INTEGER,
            cause_hypothesis TEXT NOT NULL DEFAULT '',
            cause_review TEXT NOT NULL DEFAULT 'Not reviewed'
        )
        """
    )
    existing_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(intervention_feedback)")
    }
    migrations = {
        "owner": "TEXT NOT NULL DEFAULT ''",
        "due_date": "TEXT NOT NULL DEFAULT ''",
        "status": "TEXT NOT NULL DEFAULT 'Proposed'",
        "outcome_notes": "TEXT NOT NULL DEFAULT ''",
        "follow_up_repeat_count": "INTEGER",
        "cause_hypothesis": "TEXT NOT NULL DEFAULT ''",
        "cause_review": "TEXT NOT NULL DEFAULT 'Not reviewed'",
    }
    for column, definition in migrations.items():
        if column not in existing_columns:
            connection.execute(f"ALTER TABLE intervention_feedback ADD COLUMN {column} {definition}")
    return connection


def get_feedback(
    pattern_id: str,
    db_path: Path = DEFAULT_DB,
) -> Optional[dict[str, object]]:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT * FROM intervention_feedback WHERE pattern_id = ?",
            (str(pattern_id),),
        ).fetchone()
    return dict(row) if row else None


def list_feedback(db_path: Path = DEFAULT_DB) -> list[dict[str, object]]:
    """Return the latest saved intervention record for each pattern."""
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT * FROM intervention_feedback ORDER BY updated_at DESC, pattern_id"
        ).fetchall()
    return [dict(row) for row in rows]


def save_feedback(
    pattern_id: str,
    decision: str,
    recommended_action: str,
    officer_action: str = "",
    rationale: str = "",
    db_path: Path = DEFAULT_DB,
    *,
    owner: str = "",
    due_date: str = "",
    status: str = "Proposed",
    outcome_notes: str = "",
    follow_up_repeat_count: int | None = None,
    cause_hypothesis: str = "",
    cause_review: str = "Not reviewed",
) -> dict[str, object]:
    if decision not in DECISIONS:
        raise ValueError(f"Decision must be one of: {', '.join(sorted(DECISIONS))}.")

    pattern_id = str(pattern_id).strip()
    recommended_action = str(recommended_action).strip()
    officer_action = str(officer_action).strip()
    rationale = str(rationale).strip()
    owner = str(owner).strip()
    due_date = str(due_date).strip()
    outcome_notes = str(outcome_notes).strip()
    cause_hypothesis = str(cause_hypothesis).strip()
    cause_review = str(cause_review).strip()
    status = str(status).strip()
    if not pattern_id or len(pattern_id) > 128:
        raise ValueError("Pattern ID must contain between 1 and 128 characters.")
    if not recommended_action:
        raise ValueError("A recommended action is required to record a review.")
    if len(recommended_action) > 2000:
        raise ValueError("Recommended action cannot exceed 2,000 characters.")
    if decision == "Edited" and not officer_action:
        raise ValueError("Enter the officer's revised action when selecting Edited.")
    if len(officer_action) > 1000 or len(rationale) > 1000:
        raise ValueError("Officer action and review note cannot exceed 1,000 characters.")
    if len(owner) > 120 or len(outcome_notes) > 1000:
        raise ValueError("Owner cannot exceed 120 characters and outcome notes cannot exceed 1,000 characters.")
    if status not in INTERVENTION_STATUSES:
        raise ValueError(f"Status must be one of: {', '.join(sorted(INTERVENTION_STATUSES))}.")
    if cause_review not in CAUSE_REVIEW_STATUSES:
        raise ValueError(f"Cause review must be one of: {', '.join(sorted(CAUSE_REVIEW_STATUSES))}.")
    if len(cause_hypothesis) > 1200:
        raise ValueError("Cause hypothesis cannot exceed 1,200 characters.")
    if due_date:
        try:
            due_date = datetime.fromisoformat(due_date).date().isoformat()
        except ValueError as error:
            raise ValueError("Due date must use YYYY-MM-DD format.") from error
    if follow_up_repeat_count is not None and int(follow_up_repeat_count) < 0:
        raise ValueError("Follow-up repeat count cannot be negative.")
    if follow_up_repeat_count is not None:
        follow_up_repeat_count = int(follow_up_repeat_count)
    if decision != "Edited":
        officer_action = recommended_action if decision == "Accepted" else ""

    for label, value in (
        ("Recommended action", recommended_action),
        ("Officer action", officer_action),
        ("Review note", rationale),
        ("Outcome note", outcome_notes),
        ("Cause hypothesis", cause_hypothesis),
    ):
        if any(pattern.search(value) for pattern in (_EMAIL_PATTERN, _PHONE_PATTERN, _LONG_ID_PATTERN)):
            raise ValueError(
                f"{label} must not contain email addresses, phone numbers, or long identifiers."
            )

    record = {
        "pattern_id": str(pattern_id),
        "decision": decision,
        "recommended_action": recommended_action,
        "officer_action": officer_action,
        "rationale": rationale,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "owner": owner,
        "due_date": due_date,
        "status": status,
        "outcome_notes": outcome_notes,
        "follow_up_repeat_count": follow_up_repeat_count,
        "cause_hypothesis": cause_hypothesis,
        "cause_review": cause_review,
    }
    with closing(_connect(db_path)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO intervention_feedback (
                    pattern_id, decision, recommended_action, officer_action,
                    rationale, updated_at, owner, due_date, status, outcome_notes,
                    follow_up_repeat_count, cause_hypothesis, cause_review
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pattern_id) DO UPDATE SET
                    decision = excluded.decision,
                    recommended_action = excluded.recommended_action,
                    officer_action = excluded.officer_action,
                    rationale = excluded.rationale,
                    updated_at = excluded.updated_at,
                    owner = excluded.owner,
                    due_date = excluded.due_date,
                    status = excluded.status,
                    outcome_notes = excluded.outcome_notes,
                    follow_up_repeat_count = excluded.follow_up_repeat_count,
                    cause_hypothesis = excluded.cause_hypothesis,
                    cause_review = excluded.cause_review
                """,
                (
                    record["pattern_id"],
                    record["decision"],
                    record["recommended_action"],
                    record["officer_action"],
                    record["rationale"],
                    record["updated_at"],
                    record["owner"],
                    record["due_date"],
                    record["status"],
                    record["outcome_notes"],
                    record["follow_up_repeat_count"],
                    record["cause_hypothesis"],
                    record["cause_review"],
                ),
            )
    return record

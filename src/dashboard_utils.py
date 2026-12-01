"""Data preparation and evidence-based metrics for the Streamlit dashboard."""

from __future__ import annotations

from typing import Iterable

import pandas as pd


PATTERN_METRICS = {
    "total_complaints",
    "open_count",
    "reopened_count",
    "reopened_rate",
    "first_seen",
    "last_seen",
}


def _as_bool(values: pd.Series) -> pd.Series:
    return (
        values.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "1.0", "true", "yes", "y"})
    )


def prepare_complaints(complaints: pd.DataFrame) -> pd.DataFrame:
    """Normalize fields used by filters and the dashboard without mutating input."""
    data = complaints.copy()
    if "complaint_id" not in data.columns:
        data["complaint_id"] = [f"ROW-{index + 1:06d}" for index in range(len(data))]
    data["complaint_id"] = data["complaint_id"].fillna("").astype(str).str.strip()
    if "description" not in data.columns:
        data["description"] = ""
    if "description_clean" not in data.columns:
        data["description_clean"] = data["description"].fillna("").astype(str)
    if "registered_at" not in data.columns:
        data["registered_at"] = pd.NaT
    data["registered_at"] = pd.to_datetime(data["registered_at"], errors="coerce")
    if "status" not in data.columns:
        data["status"] = "Unknown"
    raw_status = data["status"].fillna("Unknown").astype(str).str.strip().str.lower()
    data["_status"] = raw_status.map(
        lambda value: "Open"
        if value == "open"
        else "Resolved"
        if value in {"resolved", "closed"}
        else "Other"
    )
    data["status"] = data["_status"]
    if "reopened" not in data.columns:
        data["reopened"] = 0
    data["_reopened"] = _as_bool(data["reopened"])
    data["reopened"] = data["_reopened"].astype(int)
    for column in ("state", "district", "department", "category", "locality", "language"):
        if column not in data.columns:
            data[column] = "Unknown"
        data[column] = (
            data[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )
    return data


def filter_complaints(
    complaints: pd.DataFrame,
    districts: Iterable[str],
    departments: Iterable[str],
    categories: Iterable[str],
    statuses: Iterable[str],
    date_range: tuple[object, object] | None,
    states: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Apply the sidebar filters consistently to complaint-level records."""
    data = complaints.copy()
    selected_districts = set(districts or ())
    if selected_districts:
        if any(" · " in value for value in selected_districts):
            district_labels = data["district"].astype(str) + " · " + data["state"].astype(str)
            district_mask = district_labels.isin(selected_districts)
        else:
            district_mask = data["district"].isin(selected_districts)
    else:
        district_mask = pd.Series(True, index=data.index)
    mask = (
        district_mask
        & data["department"].isin(set(departments))
        & data["category"].isin(set(categories))
        & data["_status"].isin(set(statuses))
    )
    selected_states = set(states or ())
    if selected_states:
        mask &= data["state"].isin(selected_states)
    if date_range and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        timestamps = data["registered_at"]
        mask &= timestamps.ge(start) & timestamps.lt(end + pd.Timedelta(days=1))
    return data.loc[mask].copy()


def aggregate_filtered_patterns(
    patterns: pd.DataFrame,
    memberships: pd.DataFrame,
    filtered_complaints: pd.DataFrame,
) -> pd.DataFrame:
    """Recalculate pattern metrics for the currently filtered complaint subset."""
    if patterns.empty or memberships.empty or filtered_complaints.empty:
        return patterns.iloc[0:0].copy()

    member_fields = ["complaint_id", "registered_at", "_status", "_reopened"]
    if "issue_group" in filtered_complaints.columns:
        member_fields.append("issue_group")
    member_rows = memberships.merge(
        filtered_complaints[member_fields],
        on="complaint_id",
        how="inner",
    )
    if member_rows.empty:
        return patterns.iloc[0:0].copy()

    aggregates = member_rows.groupby("pattern_id", as_index=False).agg(
        total_complaints=("complaint_id", "nunique"),
        open_count=("_status", lambda values: int(values.eq("Open").sum())),
        reopened_count=("_reopened", "sum"),
        first_seen=("registered_at", "min"),
        last_seen=("registered_at", "max"),
    )
    aggregates = aggregates.loc[aggregates["total_complaints"].ge(2)].copy()
    if aggregates.empty:
        return patterns.iloc[0:0].copy()

    aggregates["reopened_count"] = aggregates["reopened_count"].astype(int)
    aggregates["reopened_rate"] = (
        aggregates["reopened_count"] / aggregates["total_complaints"] * 100
    ).round(2)
    for column in ("first_seen", "last_seen"):
        aggregates[column] = pd.to_datetime(aggregates[column], errors="coerce").dt.strftime(
            "%Y-%m-%d"
        ).fillna("")

    if "issue_group" in member_rows.columns:
        labels = member_rows.groupby("pattern_id")["issue_group"].agg(
            lambda values: values.dropna().astype(str).mode().iloc[0]
            if not values.dropna().empty
            else "Unknown"
        )
        aggregates["demo_issue_label"] = aggregates["pattern_id"].map(labels)

    pattern_context = patterns.drop(columns=list(PATTERN_METRICS), errors="ignore")
    return pattern_context.merge(aggregates, on="pattern_id", how="inner")


def add_priority_score(patterns: pd.DataFrame) -> pd.DataFrame:
    """Calculate a transparent attention-ordering index for detected patterns."""
    scored = patterns.copy()
    if scored.empty:
        scored["priority_score"] = pd.Series(dtype=float)
        return scored
    total = pd.to_numeric(scored["total_complaints"], errors="coerce").fillna(0)
    opened = pd.to_numeric(scored["open_count"], errors="coerce").fillna(0)
    reopened_rate = (
        pd.to_numeric(scored["reopened_rate"], errors="coerce")
        .fillna(0)
        .clip(0, 100)
    )
    max_total = max(float(total.max()), 1.0)
    volume_component = total / max_total * 100
    open_share_component = (opened / total.replace(0, 1) * 100).clip(0, 100)
    last_seen = pd.to_datetime(scored["last_seen"], errors="coerce")
    age_days = (pd.Timestamp.now().normalize() - last_seen).dt.days.clip(lower=0)
    recency_component = (100 * (1 - age_days / 90)).clip(0, 100).fillna(0)
    scored["priority_score"] = (
        0.40 * volume_component
        + 0.30 * reopened_rate
        + 0.20 * open_share_component
        + 0.10 * recency_component
    ).round(1)
    return scored


def summarize_intervention_metrics(
    records: Iterable[dict[str, object]],
    *,
    reference_date: object | None = None,
) -> dict[str, object]:
    """Compute P1 follow-through KPIs from officer intervention records."""
    rows = list(records)
    if not rows:
        return {
            "tracked_count": 0,
            "overdue_count": 0,
            "closed_count": 0,
            "action_closure_rate": None,
            "reviewed_causes_count": 0,
            "supported_causes_count": 0,
            "cause_acceptance_rate": None,
            "accepted_decisions_count": 0,
            "decision_acceptance_rate": None,
            "known_follow_up_count": 0,
            "avg_follow_up_repeats": None,
        }

    frame = pd.DataFrame(rows)
    today_ts = (
        pd.Timestamp(reference_date).normalize()
        if reference_date is not None
        else pd.Timestamp.now().normalize()
    )
    statuses = frame.get("status", pd.Series("Proposed", index=frame.index)).fillna("Proposed").astype(str)
    closed_mask = statuses.isin(["Completed", "Closed"])
    due = pd.to_datetime(
        frame.get("due_date", pd.Series(index=frame.index, dtype=object)),
        errors="coerce",
    ).dt.normalize()
    overdue_count = int((~closed_mask & due.notna() & due.lt(today_ts)).sum())
    tracked_count = len(frame)
    closed_count = int(closed_mask.sum())

    cause_reviews = frame.get("cause_review", pd.Series("Not reviewed", index=frame.index)).fillna("Not reviewed").astype(str)
    reviewed_mask = cause_reviews.ne("Not reviewed") & cause_reviews.ne("")
    reviewed_causes_count = int(reviewed_mask.sum())
    supported_causes_count = int(cause_reviews.eq("Supported").sum())

    decisions = frame.get("decision", pd.Series("", index=frame.index)).fillna("").astype(str)
    accepted_decisions_count = int(decisions.isin(["Accepted", "Edited"]).sum())

    follow_up_series = pd.to_numeric(
        frame.get("follow_up_repeat_count", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    known_follow_up_count = int(len(follow_up_series))
    avg_follow_up_repeats = (
        round(float(follow_up_series.mean()), 2)
        if known_follow_up_count
        else None
    )

    return {
        "tracked_count": tracked_count,
        "overdue_count": overdue_count,
        "closed_count": closed_count,
        "action_closure_rate": round(closed_count / tracked_count * 100, 1),
        "reviewed_causes_count": reviewed_causes_count,
        "supported_causes_count": supported_causes_count,
        "cause_acceptance_rate": (
            round(supported_causes_count / reviewed_causes_count * 100, 1)
            if reviewed_causes_count
            else None
        ),
        "accepted_decisions_count": accepted_decisions_count,
        "decision_acceptance_rate": round(accepted_decisions_count / tracked_count * 100, 1),
        "known_follow_up_count": known_follow_up_count,
        "avg_follow_up_repeats": avg_follow_up_repeats,
    }


def filter_records_by_location_and_query(
    frame: pd.DataFrame,
    *,
    state: str = "All states",
    district: str = "All districts",
    query: str = "",
    search_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Filter complaints or patterns by state, district, and substring query."""
    scoped = frame
    if state and state != "All states" and "state" in scoped.columns:
        scoped = scoped.loc[scoped["state"].astype(str).eq(state)]
    if district and district != "All districts" and "district" in scoped.columns:
        scoped = scoped.loc[scoped["district"].astype(str).eq(district)]
    normalized_query = str(query or "").strip().lower()
    if normalized_query and not scoped.empty:
        mask = pd.Series(False, index=scoped.index)
        for column in search_columns:
            if column in scoped.columns:
                mask |= scoped[column].fillna("").astype(str).str.lower().str.contains(normalized_query, regex=False)
        scoped = scoped.loc[mask]
    return scoped.copy()

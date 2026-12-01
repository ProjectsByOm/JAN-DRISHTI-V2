"""Explainable recent-versus-baseline complaint trend signals."""

from __future__ import annotations

import pandas as pd


ALERT_COLUMNS = [
    "state",
    "district",
    "department",
    "category",
    "baseline_count",
    "recent_count",
    "change_percent",
    "alert_reason",
    "window_start",
    "window_end",
    "detection_span_days",
]


def build_trend_alerts(
    complaints: pd.DataFrame,
    *,
    recent_days: int = 30,
    minimum_recent: int = 2,
    increase_ratio: float = 1.5,
) -> pd.DataFrame:
    """Flag district/service groups growing against the previous equal window.

    Windows are anchored to the newest date in the provided data, which makes
    historical and synthetic demo files reproducible. This is a review signal,
    not a statistical significance test or an operational risk rating.
    """
    if recent_days < 1 or minimum_recent < 1 or increase_ratio <= 1:
        raise ValueError("Window and alert thresholds must be positive; increase_ratio must exceed 1.")
    required = {"registered_at", "complaint_id"}
    missing = required.difference(complaints.columns)
    if missing:
        raise ValueError(f"Complaint data is missing columns: {sorted(missing)}")
    if complaints.empty:
        return pd.DataFrame(columns=ALERT_COLUMNS)

    data = complaints.copy()
    data["registered_at"] = pd.to_datetime(data["registered_at"], errors="coerce")
    data = data.dropna(subset=["registered_at"])
    if data.empty:
        return pd.DataFrame(columns=ALERT_COLUMNS)

    context = ["state", "district", "department", "category"]
    for column in context:
        if column not in data.columns:
            data[column] = "Unknown"
        data[column] = data[column].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    end = data["registered_at"].max().normalize() + pd.Timedelta(days=1)
    recent_start = end - pd.Timedelta(days=recent_days)
    baseline_start = recent_start - pd.Timedelta(days=recent_days)
    recent = data.loc[data["registered_at"].ge(recent_start) & data["registered_at"].lt(end)]
    baseline = data.loc[data["registered_at"].ge(baseline_start) & data["registered_at"].lt(recent_start)]
    keys = context
    recent_stats = recent.groupby(keys, dropna=False).agg(
        recent_count=("complaint_id", "nunique"),
        first_recent_at=("registered_at", "min"),
        last_recent_at=("registered_at", "max"),
    )
    baseline_counts = baseline.groupby(keys, dropna=False)["complaint_id"].nunique().rename("baseline_count")
    counts = pd.concat([baseline_counts, recent_stats], axis=1).reset_index()
    if counts.empty:
        return pd.DataFrame(columns=ALERT_COLUMNS)
    counts[["baseline_count", "recent_count"]] = counts[["baseline_count", "recent_count"]].fillna(0).astype(int)
    counts["detection_span_days"] = (
        ((counts["last_recent_at"] - counts["first_recent_at"]).dt.days + 1)
        .fillna(0)
        .clip(lower=0)
        .astype(int)
    )
    counts["change_percent"] = counts.apply(
        lambda row: round((row["recent_count"] / row["baseline_count"] - 1) * 100, 1)
        if row["baseline_count"] else None,
        axis=1,
    )
    new_issue = counts["baseline_count"].eq(0) & counts["recent_count"].ge(minimum_recent)
    growing_issue = (
        counts["baseline_count"].gt(0)
        & counts["recent_count"].ge(minimum_recent)
        & counts["recent_count"].ge(counts["baseline_count"] * increase_ratio)
    )
    alerts = counts.loc[new_issue | growing_issue].copy()
    alerts["alert_reason"] = alerts.apply(
        lambda row: "New in recent window" if row["baseline_count"] == 0 else "Increased vs previous window",
        axis=1,
    )
    alerts["window_start"] = recent_start.date().isoformat()
    alerts["window_end"] = (end - pd.Timedelta(days=1)).date().isoformat()
    return alerts[ALERT_COLUMNS].sort_values(
        ["recent_count", "change_percent", "state", "district"],
        ascending=[False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)

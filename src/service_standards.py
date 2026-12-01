"""Reference service standards and SLA thresholds for grievance patterns."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STANDARDS_FILE = PROJECT_ROOT / "data" / "service_standards.csv"


def load_service_standards(
    standards_file: str | Path = DEFAULT_STANDARDS_FILE,
) -> pd.DataFrame:
    """Load configurable category/department service-standard SLA days."""
    path = Path(standards_file)
    if not path.exists():
        return pd.DataFrame(columns=["category", "department", "sla_days", "rule_reference"])
    df = pd.read_csv(path, dtype=str).fillna("")
    df["sla_days"] = pd.to_numeric(df.get("sla_days", 10), errors="coerce").fillna(10).astype(int)
    return df


def attach_service_standards(
    patterns: pd.DataFrame,
    standards_file: str | Path = DEFAULT_STANDARDS_FILE,
) -> pd.DataFrame:
    """Attach reference SLA days, observed cluster span, and SLA review flags."""
    if patterns.empty:
        enriched = patterns.copy()
        enriched["sla_days"] = pd.Series(dtype=int)
        enriched["cluster_span_days"] = pd.Series(dtype=int)
        enriched["sla_flag"] = pd.Series(dtype=str)
        enriched["rule_reference"] = pd.Series(dtype=str)
        return enriched

    standards = load_service_standards(standards_file)
    by_category = {
        str(row["category"]).strip().casefold(): (int(row["sla_days"]), str(row["rule_reference"]))
        for row in standards.to_dict(orient="records")
        if str(row.get("category", "")).strip()
    }
    default_sla, default_rule = by_category.get("other", (10, "Default Departmental Grievance Redressal Standard"))

    enriched = patterns.copy()
    sla_days_list: list[int] = []
    rule_list: list[str] = []
    for cat in enriched.get("category", pd.Series("Other", index=enriched.index)):
        key = str(cat or "").strip().casefold()
        match = by_category.get(key)
        if match is None:
            for std_key, std_val in by_category.items():
                if std_key != "other" and std_key in key:
                    match = std_val
                    break
        days, rule = match if match is not None else (default_sla, default_rule)
        sla_days_list.append(days)
        rule_list.append(rule)

    first_seen = pd.to_datetime(enriched.get("first_seen"), errors="coerce")
    last_seen = pd.to_datetime(enriched.get("last_seen"), errors="coerce")
    span_days = ((last_seen - first_seen).dt.days + 1).fillna(1).clip(lower=1).astype(int)

    enriched["sla_days"] = sla_days_list
    enriched["cluster_span_days"] = span_days
    enriched["rule_reference"] = rule_list
    enriched["sla_flag"] = [
        "Exceeds reference SLA" if span > sla and open_cnt > 0 else "Within reference window"
        for span, sla, open_cnt in zip(
            span_days,
            sla_days_list,
            pd.to_numeric(enriched.get("open_count", 0), errors="coerce").fillna(0).astype(int),
        )
    ]
    return enriched

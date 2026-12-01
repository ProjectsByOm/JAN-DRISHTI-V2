"""Pairwise evaluation for manually labeled complaint relationships."""

from __future__ import annotations

from itertools import combinations

import pandas as pd


PAIR_COLUMNS = {"complaint_id_a", "complaint_id_b", "is_related"}


def _pair_record(left: dict[str, object], right: dict[str, object], is_related: bool) -> dict[str, object]:
    """Format one complaint pair record with language-pair metadata."""
    return {
        "complaint_id_a": str(left["complaint_id"]),
        "complaint_id_b": str(right["complaint_id"]),
        "is_related": is_related,
        "language": f"{left.get('language', 'Unknown')}–{right.get('language', 'Unknown')}",
    }


def build_synthetic_demo_pairs(complaints: pd.DataFrame, max_pairs_per_class: int = 500) -> pd.DataFrame:
    """Create demo evaluation pairs from synthetic issue_group or context-taxonomy benchmarks."""
    required = {"complaint_id", "state", "district", "department", "category", "locality"}
    missing = required.difference(complaints.columns)
    if missing:
        raise ValueError(f"Demo data is missing columns: {sorted(missing)}")
    if max_pairs_per_class < 1:
        raise ValueError("max_pairs_per_class must be positive.")

    has_issue_group = (
        "issue_group" in complaints.columns
        and complaints["issue_group"].dropna().astype(str).str.strip().ne("").any()
    )
    context = ["state", "district", "department", "category", "locality"]
    positives: list[dict[str, object]] = []
    negatives: list[dict[str, object]] = []

    if has_issue_group:
        source_mode = "synthetic_issue_group"
        for _, group in complaints.groupby(context, dropna=False, sort=True):
            for _, issue_records in group.groupby("issue_group", dropna=False, sort=True):
                for left, right in combinations(issue_records.to_dict(orient="records"), 2):
                    positives.append(_pair_record(left, right, True))
        for _, group in complaints.groupby(["state", "district", "locality"], dropna=False, sort=True):
            for left, right in combinations(group.to_dict(orient="records"), 2):
                if str(left.get("issue_group")) != str(right.get("issue_group")):
                    negatives.append(_pair_record(left, right, False))
    else:
        source_mode = "context_taxonomy_benchmark"
        generic_categories = {"", "other", "others", "unknown", "nan"}
        for _, group in complaints.groupby(context, dropna=False, sort=True):
            if str(group["category"].iloc[0]).strip().casefold() in generic_categories:
                continue
            for left, right in combinations(group.head(10).to_dict(orient="records"), 2):
                positives.append(_pair_record(left, right, True))
                if len(positives) >= max_pairs_per_class * 2:
                    break
            if len(positives) >= max_pairs_per_class * 2:
                break

        for _, group in complaints.groupby(["state", "district"], dropna=False, sort=True):
            sample = group.groupby(["department", "category"], dropna=False, sort=True).head(2).to_dict(orient="records")
            for left, right in combinations(sample, 2):
                if (left.get("department"), left.get("category")) != (right.get("department"), right.get("category")):
                    negatives.append(_pair_record(left, right, False))
                if len(negatives) >= max_pairs_per_class * 2:
                    break
            if len(negatives) >= max_pairs_per_class * 2:
                break

    pair_columns = ["complaint_id_a", "complaint_id_b", "is_related", "language"]
    positive_frame = pd.DataFrame(positives, columns=pair_columns).drop_duplicates(subset=["complaint_id_a", "complaint_id_b"]).head(max_pairs_per_class)
    negative_frame = pd.DataFrame(negatives, columns=pair_columns).drop_duplicates(subset=["complaint_id_a", "complaint_id_b"]).head(max_pairs_per_class)
    result = pd.concat([positive_frame, negative_frame], ignore_index=True)
    result.attrs["source_mode"] = source_mode
    return result


def _as_label(value: object) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "1.0", "true", "yes", "y", "related", "duplicate", "same"}:
        return True
    if normalized in {"0", "0.0", "false", "no", "n", "unrelated", "different"}:
        return False
    raise ValueError(f"Unrecognized relationship label: {value!r}. Use true/false or 1/0.")


def evaluate_labeled_pairs(
    memberships: pd.DataFrame,
    labeled_pairs: pd.DataFrame,
    known_complaint_ids: set[str] | None = None,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Compare detector cluster membership with reviewer-labeled complaint pairs.

    `labeled_pairs` must have complaint_id_a, complaint_id_b, and is_related.
    An optional `language` column enables a language-stratified score summary.
    """
    missing = PAIR_COLUMNS.difference(labeled_pairs.columns)
    if missing:
        raise ValueError(f"Labeled pairs are missing columns: {sorted(missing)}")
    if not {"pattern_id", "complaint_id"}.issubset(memberships.columns):
        raise ValueError("Membership data must contain pattern_id and complaint_id.")
    pairs = labeled_pairs.copy()
    pairs["complaint_id_a"] = pairs["complaint_id_a"].astype(str).str.strip()
    pairs["complaint_id_b"] = pairs["complaint_id_b"].astype(str).str.strip()
    if pairs.empty:
        raise ValueError("Upload at least one labeled complaint pair.")
    if pairs[["complaint_id_a", "complaint_id_b"]].eq("").to_numpy().any():
        raise ValueError("Complaint IDs in labeled pairs cannot be empty.")
    if known_complaint_ids is not None:
        known_ids = {str(value).strip() for value in known_complaint_ids}
        unknown_ids = set(pairs["complaint_id_a"]) | set(pairs["complaint_id_b"])
        unknown_ids -= known_ids
        if unknown_ids:
            examples = sorted(unknown_ids)[:5]
            raise ValueError(f"Pair file contains IDs not present in the complaint data: {examples}")
    if (pairs["complaint_id_a"] == pairs["complaint_id_b"]).any():
        raise ValueError("A complaint cannot be paired with itself.")
    pairs["actual"] = pairs["is_related"].map(_as_label)

    membership_map = memberships.groupby("complaint_id")["pattern_id"].agg(set).to_dict()
    pairs["predicted"] = pairs.apply(
        lambda row: bool(
            membership_map.get(row["complaint_id_a"], set())
            & membership_map.get(row["complaint_id_b"], set())
        ),
        axis=1,
    )

    def scores(frame: pd.DataFrame) -> dict[str, float | int]:
        tp = int((frame["actual"] & frame["predicted"]).sum())
        fp = int((~frame["actual"] & frame["predicted"]).sum())
        fn = int((frame["actual"] & ~frame["predicted"]).sum())
        tn = int((~frame["actual"] & ~frame["predicted"]).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "pairs": len(frame),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "accuracy": round((tp + tn) / len(frame), 4) if len(frame) else 0.0,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
        }

    summary = scores(pairs)
    by_language = pd.DataFrame(columns=["language", "pairs", "precision", "recall", "f1", "accuracy"])
    if "language" in pairs.columns:
        by_language = pd.DataFrame(
            [{"language": str(language), **scores(group)} for language, group in pairs.groupby("language", dropna=False)]
        )[["language", "pairs", "precision", "recall", "f1", "accuracy"]]
    return summary, by_language

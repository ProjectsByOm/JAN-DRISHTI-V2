
"""Detect recurring complaint clusters using context grouping and TF-IDF similarity."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "cleaned_complaints.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "recurring_patterns.csv"
MEMBERSHIP_OUTPUT_FILE = PROJECT_ROOT / "data" / "complaint_patterns.csv"

CONTEXT_COLUMNS = ["state", "department", "category", "district", "locality"]
SIMILARITY_THRESHOLD = 0.12
PATTERN_COLUMNS = [
    "pattern_id",
    *CONTEXT_COLUMNS,
    "total_complaints",
    "reopened_count",
    "open_count",
    "reopened_rate",
    "first_seen",
    "last_seen",
    "similarity_score",
]
MEMBERSHIP_COLUMNS = ["pattern_id", "complaint_id"]

# Transparent civic domain lexicon bridging Hindi and transliterated Hinglish
# service terms to English for deterministic first-pass clustering.
HINDI_ENGLISH_TERMS = {
    "पानी": "water",
    "पेयजल": "drinking water",
    "जल": "water",
    "टैंकर": "tanker",
    "पाइपलाइन": "pipeline",
    "पाइप": "pipe",
    "लीकेज": "leakage",
    "रिसाव": "leakage",
    "आपूर्ति": "supply",
    "रुकावट": "interruption",
    "दबाव": "pressure",
    "सड़क": "road",
    "क्षतिग्रस्त": "damaged",
    "गड्ढों": "potholes",
    "गड्ढे": "potholes",
    "फुटपाथ": "footpath",
    "अतिक्रमण": "encroachment",
    "मरम्मत": "repair",
    "बिजली": "electricity",
    "कटौती": "outage",
    "ट्रांसफार्मर": "transformer",
    "फीडर": "feeder",
    "वोल्टेज": "voltage",
    "तार": "wire",
    "खंभा": "pole",
    "नाली": "drain",
    "नालियों": "drain",
    "सीवर": "sewer",
    "जलभराव": "waterlogging",
    "कचरा": "garbage",
    "कूड़ा": "garbage",
    "गंदगी": "garbage",
    "सफाई": "cleaning",
    "प्रकाश": "lighting",
    "बत्ती": "light",
    "स्ट्रीट": "street",
    "लाइट": "light",
    "खाता": "khata",
    "राजस्व": "revenue",
    "क्षेत्र": "area",
    "जिले": "district",
    "वार्ड": "ward",
    "अनुरोध": "request",
    "जांच": "inspection",
    "शिकायत": "complaint",
    "सेवा": "service",
    "आवेदन": "request",
    "paani": "water",
    "pani": "water",
    "bijli": "electricity",
    "sadak": "road",
    "gaddhe": "potholes",
    "gaddha": "potholes",
    "kachra": "garbage",
    "naali": "drain",
    "nali": "drain",
    "safai": "cleaning",
}


def _normalize_description(value: object) -> str:
    """Normalize text and bridge a few common Hindi service terms to English."""
    text = re.sub(r"\s+", " ", str(value or "").lower()).strip()
    for hindi, english in sorted(HINDI_ENGLISH_TERMS.items(), key=lambda item: len(item[0]), reverse=True):
        text = re.sub(
            rf"(?<![\w\u0900-\u097f]){re.escape(hindi)}(?![\w\u0900-\u097f])",
            english,
            text,
        )
    return text


class _UnionFind:
    """Disjoint-set structure for merging text pairs above the similarity threshold."""

    def __init__(self, size: int) -> None:
        self.parents = list(range(size))

    def find(self, value: int) -> int:
        """Return the canonical root index with path halving."""
        while self.parents[value] != value:
            self.parents[value] = self.parents[self.parents[value]]
            value = self.parents[value]
        return value

    def union(self, left: int, right: int) -> None:
        """Merge the sets containing left and right indices."""
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parents[right_root] = left_root


def _text_features() -> FeatureUnion:
    """Build combined word and character TF-IDF vectorizer."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(1, 4),
                ),
            ),
        ],
        transformer_weights={"word": 0.7, "character": 0.3},
    )


def _pattern_id(context_values: Sequence[Any], texts: Sequence[str]) -> str:
    """Compute a deterministic SHA-256 pattern ID from context and member texts."""
    identity = json.dumps(
        [list(context_values), sorted(texts)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"PAT-{digest.upper()}"


def _find_text_clusters(group: pd.DataFrame, threshold: float) -> list[dict[str, Any]]:
    """Cluster normalized complaint descriptions within one location/service group."""
    nonempty = group[
        group["_normalized_text"].str.contains(r"\w", regex=True, na=False)
    ]
    text_groups = nonempty.groupby("_normalized_text", sort=True).groups
    texts = list(text_groups)

    if not texts:
        return []

    union_find = _UnionFind(len(texts))
    accepted_edges: list[tuple[int, int, float]] = []

    if len(texts) > 1:
        features = normalize(_text_features().fit_transform(texts)).tocsr()
        similarities = (features @ features.T).tocsr()

        for left in range(len(texts)):
            row = similarities.getrow(left)
            for right, score in zip(row.indices, row.data):
                if right > left and score >= threshold:
                    union_find.union(left, right)
                    accepted_edges.append((left, right, float(score)))

    components: dict[int, list[str]] = {}
    for index, text in enumerate(texts):
        root = union_find.find(index)
        components.setdefault(root, []).append(text)

    edge_scores: dict[int, list[float]] = {}
    for left, _right, score in accepted_edges:
        root = union_find.find(left)
        edge_scores.setdefault(root, []).append(score)

    clusters: list[dict[str, Any]] = []
    for root, cluster_texts in components.items():
        complaint_indexes = [
            index
            for text in cluster_texts
            for index in text_groups[text]
        ]
        if len(complaint_indexes) < 2:
            continue

        scores = edge_scores.get(root, [1.0])
        clusters.append(
            {
                "texts": cluster_texts,
                "complaint_indexes": complaint_indexes,
                "similarity_score": round(sum(scores) / len(scores), 3),
            }
        )

    return clusters


def _as_bool(values: pd.Series) -> pd.Series:
    """Coerce common boolean string/numeric representations to bool."""
    return (
        values.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["1", "1.0", "true", "yes", "y"])
    )


def _summarize_cluster(
    context_values: tuple[Any, ...],
    cluster: dict[str, Any],
    df: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build one pattern summary record and its complaint membership rows."""
    member_rows = df.loc[cluster["complaint_indexes"]]
    pattern_id = _pattern_id(context_values, cluster["texts"])
    total_complaints = len(member_rows)
    reopened_count = int(member_rows["_reopened"].sum())
    open_count = int(member_rows["_open"].sum())

    registered = (
        pd.to_datetime(member_rows["registered_at"], errors="coerce").dropna()
        if "registered_at" in member_rows.columns
        else pd.Series(dtype="datetime64[ns]")
    )
    first_seen = registered.min().date().isoformat() if not registered.empty else ""
    last_seen = registered.max().date().isoformat() if not registered.empty else ""

    summary_row = {
        "pattern_id": pattern_id,
        **dict(zip(CONTEXT_COLUMNS, context_values)),
        "total_complaints": total_complaints,
        "reopened_count": reopened_count,
        "open_count": open_count,
        "reopened_rate": round(reopened_count / total_complaints * 100, 2),
        "first_seen": first_seen,
        "last_seen": last_seen,
        "similarity_score": cluster["similarity_score"],
    }
    members = [
        {"pattern_id": pattern_id, "complaint_id": complaint_id}
        for complaint_id in member_rows["complaint_id"]
    ]
    return summary_row, members


def detect_patterns(
    input_file: str | Path = INPUT_FILE,
    output_file: str | Path = OUTPUT_FILE,
    membership_file: str | Path = MEMBERSHIP_OUTPUT_FILE,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detect recurring complaint clusters and write pattern and membership CSVs."""
    df = pd.read_csv(input_file)
    if "state" not in df.columns:
        df["state"] = "Unknown"
    required_columns = {"complaint_id", "description_clean", *CONTEXT_COLUMNS}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    for column in CONTEXT_COLUMNS:
        df[column] = (
            df[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )

    df["_normalized_text"] = df["description_clean"].fillna("").map(_normalize_description)
    df["_reopened"] = (
        _as_bool(df["reopened"])
        if "reopened" in df.columns
        else False
    )
    df["_open"] = (
        df["status"].fillna("").astype(str).str.strip().str.lower().eq("open")
        if "status" in df.columns
        else False
    )

    pattern_rows = []
    membership_rows = []

    for context_values, group in df.groupby(
        CONTEXT_COLUMNS,
        dropna=False,
        sort=True,
    ):
        for cluster in _find_text_clusters(group, similarity_threshold):
            summary_row, members = _summarize_cluster(context_values, cluster, df)
            pattern_rows.append(summary_row)
            membership_rows.extend(members)

    patterns = pd.DataFrame(pattern_rows, columns=PATTERN_COLUMNS)
    memberships = pd.DataFrame(membership_rows, columns=MEMBERSHIP_COLUMNS)

    patterns = patterns.sort_values(
        by=["total_complaints", "pattern_id"],
        ascending=[False, True],
    ).reset_index(drop=True)
    memberships = memberships.sort_values(
        by=["pattern_id", "complaint_id"],
    ).reset_index(drop=True)

    patterns.to_csv(output_file, index=False, encoding="utf-8-sig")
    memberships.to_csv(membership_file, index=False, encoding="utf-8-sig")

    print("Text-based recurring complaint detection completed.")
    print(f"Patterns found: {len(patterns)}")
    print(f"Saved patterns to: {output_file}")
    print(f"Saved complaint membership to: {membership_file}")
    return patterns, memberships


if __name__ == "__main__":
    detect_patterns()

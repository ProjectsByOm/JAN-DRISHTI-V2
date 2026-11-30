"""Apply a small, editable alias-to-canonical service taxonomy."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAPPING_FILE = PROJECT_ROOT / "data" / "taxonomy_mapping.csv"
MAPPING_COLUMNS = {"field", "source_value", "canonical_value"}
SUPPORTED_FIELDS = {"department", "category", "language"}


def apply_taxonomy_mapping(
    complaints: pd.DataFrame,
    mapping_file: str | Path = DEFAULT_MAPPING_FILE,
) -> pd.DataFrame:
    """Canonicalize configured department/category/language aliases.

    Source values are retained in `<field>_source` whenever an alias changes,
    making the transformation reviewable and reversible.
    """
    data = complaints.copy()
    path = Path(mapping_file)
    if not path.exists():
        return data
    mapping = pd.read_csv(path, dtype=str).fillna("")
    missing = MAPPING_COLUMNS.difference(mapping.columns)
    if missing:
        raise ValueError(f"Taxonomy mapping is missing columns: {sorted(missing)}")
    mapping["field"] = mapping["field"].str.strip().str.lower()
    mapping["source_value"] = mapping["source_value"].str.strip().str.casefold()
    mapping["canonical_value"] = mapping["canonical_value"].str.strip()
    blank_targets = mapping["source_value"].ne("") & mapping["canonical_value"].eq("")
    if blank_targets.any():
        raise ValueError("Every taxonomy alias must have a canonical_value.")
    invalid = mapping.loc[~mapping["field"].isin(SUPPORTED_FIELDS)]
    if not invalid.empty:
        raise ValueError(f"Unsupported taxonomy field(s): {sorted(invalid['field'].unique())}")
    duplicate_aliases = mapping.duplicated(subset=["field", "source_value"], keep=False)
    if duplicate_aliases.any():
        duplicates = mapping.loc[duplicate_aliases, ["field", "source_value"]].drop_duplicates()
        raise ValueError(f"Taxonomy aliases must be unique: {duplicates.to_dict(orient='records')}")

    for field in SUPPORTED_FIELDS:
        if field not in data.columns:
            continue
        aliases = mapping.loc[mapping["field"].eq(field) & mapping["source_value"].ne("")]
        lookup = dict(zip(aliases["source_value"], aliases["canonical_value"]))
        if not lookup:
            continue
        original = data[field].fillna("").astype(str).str.strip()
        canonical = original.map(lambda value: lookup.get(value.casefold(), value))
        changed = canonical.ne(original)
        if changed.any():
            source_column = f"{field}_source"
            if source_column not in data.columns:
                data[source_column] = original
            else:
                existing = data[source_column].fillna("").astype(str)
                data[source_column] = existing.where(existing.ne(""), original)
            data[field] = canonical
    return data

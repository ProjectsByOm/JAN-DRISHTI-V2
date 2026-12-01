"""Evaluation lab and About JAN-DRISHTI views."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.evaluation import build_synthetic_demo_pairs, evaluate_labeled_pairs
from src.export_utils import to_safe_csv_bytes
from src.intervention_tracker import list_ai_audit
from src.pipeline import MAX_UPLOAD_BYTES, validate_uploaded_csv_size
from src.ui.theme import section_header


def _show_evaluation_scores(summary: dict[str, float | int], by_language: pd.DataFrame) -> None:
    metrics = st.columns(4)
    metrics[0].metric("Labeled pairs", f"{summary['pairs']:,}")
    metrics[1].metric("Precision", f"{summary['precision']:.1%}")
    metrics[2].metric("Recall", f"{summary['recall']:.1%}")
    metrics[3].metric("F1", f"{summary['f1']:.1%}")
    st.caption(
        f"Confusion counts: {summary['true_positive']} true positives · "
        f"{summary['false_positive']} false positives · {summary['false_negative']} false negatives · "
        f"{summary['true_negative']} true negatives. A pair is predicted related if both complaints share a detected pattern."
    )
    if not by_language.empty:
        st.markdown("##### Scores by language pair")
        st.dataframe(by_language, width="stretch", hide_index=True)
    st.caption("Do not use these metrics as a production claim unless the labels are representative and independently reviewed.")


def render_evaluation_lab(memberships: pd.DataFrame, complaints: pd.DataFrame) -> None:
    """Render the labeled-pair Evaluation lab page."""
    section_header(
        "EVALUATION LAB",
        "Measure pattern quality against reviewer labels",
        "Upload a CSV of manually reviewed complaint pairs. Related means the reviewers agree the pair describes the same underlying service issue.",
    )
    st.warning("Evaluation is only as trustworthy as its human labels. Use de-identified records and report language-specific results; this upload is evaluated in memory and is not saved by the app.")
    template = pd.DataFrame(columns=["complaint_id_a", "complaint_id_b", "is_related", "language"])
    st.download_button(
        "Download labeled-pair CSV template",
        to_safe_csv_bytes(template),
        file_name="jan-drishti-labeled-pairs-template.csv",
        mime="text/csv",
    )
    st.code(
        "complaint_id_a,complaint_id_b,is_related,language\n"
        "COMPLAINT-000001,COMPLAINT-000014,true,Hindi\n"
        "COMPLAINT-000002,COMPLAINT-000090,false,English",
        language="csv",
    )

    if st.button("Evaluate bundled demo benchmark pairs", key="evaluate-synthetic-demo"):
        try:
            demo_pairs = build_synthetic_demo_pairs(complaints)
            summary, by_language = evaluate_labeled_pairs(
                memberships,
                demo_pairs,
                known_complaint_ids=set(complaints["complaint_id"].astype(str)),
            )
        except ValueError as error:
            st.error(f"Could not evaluate bundled demo labels: {error}")
        else:
            if demo_pairs.attrs.get("source_mode") == "synthetic_issue_group":
                st.warning("These labels come from the demo generator's synthetic issue_group field. This is a workflow demonstration, not evidence of real-world accuracy.")
            else:
                st.info("Benchmark pairs are derived deterministically from shared (state, district, department, category, locality) context vs. cross-category district pairs in the bundled dataset. Upload reviewer-labeled pairs for real-world validation.")
            _show_evaluation_scores(summary, by_language)

    uploaded = st.file_uploader("Upload reviewer-labeled pairs", type=["csv"], key="evaluation-pairs-upload")
    if uploaded is None:
        st.info("No evaluation file uploaded. Include both positive and negative examples for meaningful precision and recall.")
        return
    try:
        validate_uploaded_csv_size(len(uploaded.getvalue()), max_bytes=MAX_UPLOAD_BYTES)
        labeled_pairs = pd.read_csv(uploaded, dtype=str)
        summary, by_language = evaluate_labeled_pairs(
            memberships,
            labeled_pairs,
            known_complaint_ids=set(complaints["complaint_id"].astype(str)),
        )
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not evaluate this file: {error}")
        return
    _show_evaluation_scores(summary, by_language)


def render_about(complaints: pd.DataFrame, patterns: pd.DataFrame) -> None:
    """Render the About JAN-DRISHTI system notes page."""
    section_header(
        "ABOUT THE SYSTEM",
        "A decision-support prototype",
        "JAN-DRISHTI is designed to help teams find repeat service issues and investigate prevention opportunities.",
    )
    st.markdown("### How the dashboard works")
    st.markdown(
        "1. **Prepare records:** normalize text, locations, status, and dates.\n"
        "2. **Find patterns:** compare word and character TF-IDF representations inside state, district, department, category, and locality groups.\n"
        "3. **Review evidence:** inspect complaint excerpts and reopen/open signals linked to each cluster.\n"
        "4. **Request an AI hypothesis:** Gemini receives only the selected complaint or pattern excerpts, after basic identifier screening.\n"
        "5. **Record officer response:** accept, edit, or reject a proposed pattern intervention."
    )
    st.markdown("### Important interpretation limits")
    st.warning(
        "Similar text does not establish a shared cause. Priority is a relative sorting index, not a severity rating. "
        "AI outputs are hypotheses and must be checked against source records."
    )
    st.markdown("### P1 alignment & pilot measures")
    st.markdown(
        "- **Target context:** Built for CM Helpline 181 & line departments (with a one-click **MP 181 focus** preset in the sidebar).\n"
        "- **Repeat-prevention focus:** Tracks reopened share, 30-day emerging trend alerts, reference SLA windows (`data/service_standards.csv`), root-cause acceptance, action closure rate, and follow-up repeat counts.\n"
        "- **Speech-to-text & guardrails:** Consented voice-to-text intake requires explicit consent; no automated adverse action against complainants or officers; PII/location screening and persistent AI model output audit trail in SQLite."
    )
    st.markdown("### Current filtered scope")
    states_count = int(complaints["state"].nunique()) if "state" in complaints.columns and not complaints.empty else 0
    sla_exceeded = (
        int(patterns["sla_flag"].eq("Exceeds reference SLA").sum())
        if not patterns.empty and "sla_flag" in patterns.columns
        else 0
    )
    audit_count = len(list_ai_audit(limit=500))
    st.write(
        f"{len(complaints):,} complaints across {states_count:,} states/UTs · "
        f"{len(patterns):,} recurring clusters · {sla_exceeded:,} SLA exceedance flags · "
        f"{audit_count:,} logged AI audit entries"
    )
    if "record_type" in complaints.columns and not complaints.empty:
        provenance = (
            complaints["record_type"]
            .fillna("UNSPECIFIED")
            .astype(str)
            .value_counts()
            .rename_axis("Source classification")
            .reset_index(name="Records")
        )
        st.dataframe(provenance, width="stretch", hide_index=True)
    st.write("The India Complaint Map uses sourced district boundaries and approximate district centroids, never randomized complaint coordinates.")
    st.write("The review database is local to this app instance; hosted storage may not persist across restarts.")

"""JAN-DRISHTI grievance intelligence dashboard entrypoint."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard_utils import (
    add_priority_score,
    aggregate_filtered_patterns,
    filter_complaints,
    prepare_complaints,
)
from src.geography import load_district_geography
from src.pipeline import MAX_UPLOAD_BYTES, run_pipeline, validate_uploaded_csv_size
from src.service_standards import attach_service_standards
from src.ui.theme import inject_theme, render_page_header
from src.views.analytics import (
    render_complaint_analytics,
    render_districts,
    render_india_map,
    render_overview,
    render_patterns,
    render_trend_alerts,
)
from src.views.evaluation_about import render_about, render_evaluation_lab
from src.views.intelligence import (
    render_action_center,
    render_intervention_tracker,
    render_root_cause,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
COMPLAINTS_FILE = DATA_DIR / "cleaned_complaints.csv"
PATTERNS_FILE = DATA_DIR / "recurring_patterns.csv"
MEMBERSHIP_FILE = DATA_DIR / "complaint_patterns.csv"

NAV_ITEMS: list[str] = [
    "Executive overview",
    "Complaint analytics",
    "Emerging trend alerts",
    "India Complaint Map",
    "Root-cause intelligence",
    "Recurring patterns",
    "District intelligence",
    "Preventive action center",
    "Intervention tracker",
    "Evaluation lab",
    "About JAN-DRISHTI",
]


def _dashboard_data_version() -> tuple[tuple[str, int, int], ...]:
    """Compute a cache key from mtimes and sizes of active data files."""
    return tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size)
        for path in (
            COMPLAINTS_FILE,
            PATTERNS_FILE,
            MEMBERSHIP_FILE,
            DATA_DIR / "india_district_lookup.csv",
            DATA_DIR / "india_districts_map.geojson",
        )
        if path.exists()
    )


@st.cache_data(show_spinner=False, ttl=300)
def load_dashboard_data(data_version: tuple[tuple[str, int, int], ...]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and normalize complaints, recurring patterns, and memberships."""
    del data_version
    complaints = prepare_complaints(pd.read_csv(COMPLAINTS_FILE))
    patterns = pd.read_csv(PATTERNS_FILE)
    memberships = pd.read_csv(MEMBERSHIP_FILE)
    if "complaint_id" in memberships:
        memberships["complaint_id"] = memberships["complaint_id"].fillna("").astype(str).str.strip()
    if "pattern_id" in memberships:
        memberships["pattern_id"] = memberships["pattern_id"].fillna("").astype(str).str.strip()
    return complaints, patterns, memberships


@st.cache_data(show_spinner=False)
def load_dashboard_geography(data_version: tuple[tuple[str, int, int], ...]) -> tuple[pd.DataFrame, dict]:
    """Load district geography catalog and display GeoJSON."""
    del data_version
    return load_district_geography()


def _render_csv_uploader() -> None:
    """Render sidebar uploader to automate preprocessing, pattern detection, and refresh."""
    with st.expander("Upload & automate CSV", expanded=False):
        st.caption("Upload a raw complaint CSV (must include `description`) to run preprocessing, taxonomy mapping, pattern detection, and refresh the dashboard.")
        uploaded_csv = st.file_uploader(
            "Choose complaints CSV",
            type=["csv"],
            key="pipeline_csv_uploader",
            label_visibility="collapsed",
        )
        if st.button(
            "Process CSV & update dashboard",
            type="primary",
            width="stretch",
            disabled=uploaded_csv is None,
            key="run_upload_pipeline_btn",
        ):
            temp_path: Path | None = None
            try:
                raw_bytes = uploaded_csv.getvalue()
                validate_uploaded_csv_size(len(raw_bytes), max_bytes=MAX_UPLOAD_BYTES)
                with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                    tmp.write(raw_bytes)
                    temp_path = Path(tmp.name)
                with st.spinner("Running preprocessing & pattern detection..."):
                    summary = run_pipeline(temp_path, data_dir=DATA_DIR)
            except (ValueError, KeyError, FileNotFoundError, pd.errors.ParserError, UnicodeDecodeError) as error:
                st.error(f"Could not process CSV: {error}")
            else:
                load_dashboard_data.clear()
                for filter_key in (
                    "filter_states",
                    "filter_districts",
                    "filter_departments",
                    "filter_categories",
                    "filter_statuses",
                    "filter_dates",
                ):
                    st.session_state.pop(filter_key, None)
                st.session_state["pipeline_status_msg"] = (
                    f"Automated pipeline complete: {summary['total_complaints']:,} complaints -> "
                    f"{summary['patterns_found']:,} recurring patterns loaded."
                )
                st.rerun()
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        if "pipeline_status_msg" in st.session_state:
            st.success(st.session_state.pop("pipeline_status_msg"))


def _make_sidebar(complaints: pd.DataFrame) -> tuple:
    """Render sidebar navigation, global filters, and CSV automation controls."""
    with st.sidebar:
        st.markdown(
            '<div class="jd-brand"><div class="jd-logo">JD</div><div>'
            '<div class="jd-brand-name">JAN-DRISHTI</div>'
            '<div class="jd-brand-sub">Grievance intelligence</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### WORKSPACE")
        page = st.radio("Dashboard section", NAV_ITEMS, label_visibility="collapsed", key="workspace_page")
        st.divider()
        st.markdown("##### GLOBAL FILTERS")
        st.caption("Filters apply across the dashboard. Leave State and District blank for all locations.")

        states = sorted(state for state in complaints["state"].dropna().unique().tolist() if state != "Unknown")
        st.session_state.setdefault("filter_states", [])
        st.session_state.setdefault("filter_districts", [])
        if "Madhya Pradesh" in states:
            preset_cols = st.columns(2, gap="small")
            with preset_cols[0]:
                if st.button("MP 181 focus", width="stretch", help="Filter to Madhya Pradesh (CM Helpline 181 pilot context)"):
                    st.session_state["filter_states"] = ["Madhya Pradesh"]
                    st.session_state["filter_districts"] = []
            with preset_cols[1]:
                if st.button("All India", width="stretch", help="Clear state and district filters"):
                    st.session_state["filter_states"] = []
                    st.session_state["filter_districts"] = []

        selected_states = st.multiselect(
            "State / union territory",
            states,
            placeholder="All states and union territories",
            key="filter_states",
            help="Filter dashboard records by state or union territory.",
        )
        state_scope = complaints.loc[complaints["state"].isin(selected_states)] if selected_states else complaints
        districts = sorted((state_scope["district"].astype(str) + " · " + state_scope["state"].astype(str)).dropna().unique().tolist())
        st.session_state["filter_districts"] = [d for d in st.session_state.get("filter_districts", []) if d in districts]
        departments = sorted(complaints["department"].dropna().unique().tolist())
        categories = sorted(complaints["category"].dropna().unique().tolist())
        statuses = ["Open", "Resolved", "Other"]

        selected_districts = st.multiselect("District", districts, placeholder="All districts in selected scope", key="filter_districts", help="Filter to one or more districts within the selected state scope.")
        selected_departments = st.multiselect("Department", departments, default=departments, key="filter_departments", help="Filter by responsible department.")
        selected_categories = st.multiselect("Category", categories, default=categories, key="filter_categories", help="Filter by public-service category.")
        selected_statuses = st.multiselect("Complaint status", statuses, default=statuses, key="filter_statuses", help="Filter by resolution status.")

        valid_dates = complaints["registered_at"].dropna()
        if valid_dates.empty:
            today = pd.Timestamp.now().date()
            default_dates = (today, today)
            min_date = max_date = today
        else:
            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()
            default_dates = (min_date, max_date)

        selected_dates = st.date_input("Registration window", value=default_dates, min_value=min_date, max_value=max_date, key="filter_dates")
        if isinstance(selected_dates, (tuple, list)):
            selected_values = [value for value in selected_dates if value is not None]
            if len(selected_values) >= 2:
                selected_dates = (selected_values[0], selected_values[1])
            elif len(selected_values) == 1:
                selected_dates = (selected_values[0], selected_values[0])
            else:
                selected_dates = default_dates
        elif selected_dates is None:
            selected_dates = default_dates
        else:
            selected_dates = (selected_dates, selected_dates)

        st.divider()
        _render_csv_uploader()
        st.markdown(f'<div class="jd-source">DATA<br><strong>{len(complaints):,}</strong> active complaints loaded</div>', unsafe_allow_html=True)
    return page, selected_states, selected_districts, selected_departments, selected_categories, selected_statuses, selected_dates


def _validate_inputs(complaints: pd.DataFrame, patterns: pd.DataFrame, memberships: pd.DataFrame) -> None:
    """Validate required schema columns before rendering dashboard views."""
    complaint_required = {"complaint_id", "description_clean", "registered_at", "department", "category", "state", "district", "locality", "status", "reopened"}
    pattern_required = {"pattern_id", "department", "category", "state", "district", "locality", "total_complaints", "open_count", "reopened_count", "reopened_rate", "first_seen", "last_seen", "similarity_score"}
    membership_required = {"pattern_id", "complaint_id"}
    for label, frame, required in (
        ("Complaint data", complaints, complaint_required),
        ("Pattern data", patterns, pattern_required),
        ("Membership data", memberships, membership_required),
    ):
        missing = required.difference(frame.columns)
        if missing:
            st.error(f"{label} is missing required fields: {', '.join(sorted(missing))}.")
            st.stop()


def main() -> None:
    """Configure and render the JAN-DRISHTI Streamlit application."""
    st.set_page_config(
        page_title="JAN-DRISHTI | Grievance Intelligence",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    missing_files = [path.name for path in (COMPLAINTS_FILE, PATTERNS_FILE, MEMBERSHIP_FILE) if not path.exists()]
    if missing_files:
        st.error(f"Required analysis files are missing: {', '.join(missing_files)}")
        st.code("python -m src.pipeline --launch", language="powershell")
        st.stop()

    version = _dashboard_data_version()
    complaints, patterns_source, memberships = load_dashboard_data(version)
    _validate_inputs(complaints, patterns_source, memberships)

    page, states, districts, departments, categories, statuses, dates = _make_sidebar(complaints)
    filtered_complaints = filter_complaints(
        complaints,
        districts,
        departments,
        categories,
        statuses,
        dates,
        states=states,
    )
    filtered_patterns = attach_service_standards(
        add_priority_score(aggregate_filtered_patterns(patterns_source, memberships, filtered_complaints))
    )

    render_page_header(page)
    if page == "Executive overview":
        render_overview(filtered_complaints, filtered_patterns)
    elif page == "Complaint analytics":
        render_complaint_analytics(filtered_complaints)
    elif page == "Emerging trend alerts":
        alert_scope = filter_complaints(complaints, districts, departments, categories, statuses, None, states=states)
        render_trend_alerts(alert_scope)
    elif page == "India Complaint Map":
        district_catalog, map_geojson = load_dashboard_geography(version)
        render_india_map(filtered_complaints, filtered_patterns, district_catalog, map_geojson)
    elif page == "Root-cause intelligence":
        render_root_cause(filtered_complaints, filtered_patterns, memberships, version)
    elif page == "Recurring patterns":
        render_patterns(filtered_patterns)
    elif page == "District intelligence":
        render_districts(filtered_complaints, filtered_patterns)
    elif page == "Preventive action center":
        render_action_center(filtered_patterns, version)
    elif page == "Intervention tracker":
        render_intervention_tracker(filtered_patterns)
    elif page == "Evaluation lab":
        render_evaluation_lab(memberships, complaints)
    else:
        render_about(filtered_complaints, filtered_patterns)

    st.markdown(
        '<div class="jd-footer">JAN-DRISHTI · Public service grievance intelligence · Human review required</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

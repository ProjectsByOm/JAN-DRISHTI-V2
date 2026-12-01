"""JAN-DRISHTI grievance intelligence dashboard."""

import html
import importlib
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google.genai.errors import APIError

from src.ai_engine import (
    analyze_complaint,
    analyze_pattern,
    redact_sensitive_text,
)
from src import dashboard_utils as _dashboard_utils
_dashboard_utils = importlib.reload(_dashboard_utils)
add_priority_score = _dashboard_utils.add_priority_score
aggregate_filtered_patterns = _dashboard_utils.aggregate_filtered_patterns
filter_complaints = _dashboard_utils.filter_complaints
filter_records_by_location_and_query = _dashboard_utils.filter_records_by_location_and_query
prepare_complaints = _dashboard_utils.prepare_complaints
summarize_intervention_metrics = _dashboard_utils.summarize_intervention_metrics
from src.evaluation import build_synthetic_demo_pairs, evaluate_labeled_pairs
from src.export_utils import to_safe_csv_bytes
from src.geography import (
    attach_district_geography,
    load_district_geography,
)
from src import intervention_tracker as _intervention_tracker

# Streamlit reruns scripts in a long-lived process; reload the local tracker so
# schema changes are picked up during development instead of retaining stale code.
_intervention_tracker = importlib.reload(_intervention_tracker)
CAUSE_REVIEW_STATUSES = _intervention_tracker.CAUSE_REVIEW_STATUSES
DECISIONS = _intervention_tracker.DECISIONS
INTERVENTION_STATUSES = _intervention_tracker.INTERVENTION_STATUSES
get_feedback = _intervention_tracker.get_feedback
list_feedback = _intervention_tracker.list_feedback
save_feedback = _intervention_tracker.save_feedback
from src.map_view import MAP_MODES, aggregate_map_metrics, build_india_map
from src.pattern_analysis import representative_examples
from src.trend_alerts import build_trend_alerts


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
COMPLAINTS_FILE = DATA_DIR / "cleaned_complaints.csv"
PATTERNS_FILE = DATA_DIR / "recurring_patterns.csv"
MEMBERSHIP_FILE = DATA_DIR / "complaint_patterns.csv"

NAV_ITEMS = [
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

COLORS = {
    "background": "#070D19",
    "sidebar": "#0B1324",
    "card": "#111C30",
    "border": "#1F304A",
    "cyan": "#38BDF8",
    "teal": "#2DD4BF",
    "warning": "#F59E0B",
    "critical": "#FB7185",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}
COLOR_SEQUENCE = [COLORS["cyan"], COLORS["teal"], "#818CF8", COLORS["warning"], "#34D399", COLORS["critical"]]
STATUS_COLORS = {
    "Open": COLORS["warning"],
    "Resolved": COLORS["teal"],
    "Other": COLORS["muted"],
}

CATEGORY_ACTIONS = {
    "Water": "Schedule a locality-level supply and pressure inspection; record the inspection result and verify whether the same issue recurs.",
    "Electricity": "Review outage and voltage logs for the locality, then schedule a peak-hour feeder or transformer inspection if records support it.",
    "Road": "Verify the reported road segment in the field and add a dated repair and post-repair inspection to the maintenance queue.",
    "Drainage": "Inspect the affected drain segment, document blockage or overflow evidence, and schedule follow-up cleaning based on observed conditions.",
    "Streetlight": "Check the reported streetlight locations after dark, record failed units, and schedule repairs with a follow-up night inspection.",
    "Other": "Review the linked complaints as a group, identify the responsible service workflow, and assign a documented follow-up review.",
}


def _dashboard_data_version():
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
def load_dashboard_data(data_version):
    complaints = prepare_complaints(pd.read_csv(COMPLAINTS_FILE))
    patterns = pd.read_csv(PATTERNS_FILE)
    memberships = pd.read_csv(MEMBERSHIP_FILE)
    for frame, column in ((memberships, "complaint_id"),):
        if column in frame:
            frame[column] = frame[column].fillna("").astype(str).str.strip()
    if "pattern_id" in memberships:
        memberships["pattern_id"] = memberships["pattern_id"].fillna("").astype(str).str.strip()
    return complaints, patterns, memberships


@st.cache_data(show_spinner=False)
def load_dashboard_geography(data_version):
    return load_district_geography()


def _inject_theme():
    st.markdown(
        """
        <style>
        :root {
          --jd-bg:#070D19; --jd-sidebar:#0B1324; --jd-card:#111C30;
          --jd-card-elevated:#16243D; --jd-border:#1F304A;
          --jd-cyan:#38BDF8; --jd-teal:#2DD4BF; --jd-indigo:#818CF8;
          --jd-warning:#F59E0B; --jd-critical:#FB7185; --jd-text:#F1F5F9;
          --jd-muted:#94A3B8; --jd-soft:#CBD5E1;
        }
        .stApp { background:radial-gradient(circle at top right, rgba(56,189,248,0.06), transparent 36%), var(--jd-bg); color:var(--jd-text); }
        [data-testid="stHeader"] { background:rgba(7,13,25,0.88); backdrop-filter:blur(8px); }
        [data-testid="stAppViewContainer"] { background:transparent; }
        .block-container { max-width:1540px; padding:1.45rem 2.25rem 3.3rem; }
        h1,h2,h3,h4,p,label { color:var(--jd-text); }
        [data-testid="stSidebar"] { background:linear-gradient(180deg, #0D172B 0%, var(--jd-sidebar) 100%); border-right:1px solid var(--jd-border); }
        [data-testid="stSidebar"] > div:first-child { padding-top:1rem; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:var(--jd-muted); }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { color:#DCE6F2; border-radius:8px; padding:2px 4px; transition:color .15s ease; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { color:var(--jd-cyan); }
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#B6C4D6; font-size:.77rem; font-weight:650; }
        [data-testid="stVerticalBlockBorderWrapper"] { background:var(--jd-card); border:1px solid var(--jd-border); border-radius:14px; }
        [data-testid="stDataFrame"] { border:1px solid var(--jd-border); border-radius:11px; overflow:hidden; }
        [data-testid="stCaptionContainer"] { color:var(--jd-muted); }
        div[data-testid="stButton"] button, div[data-testid="stFormSubmitButton"] button,
        [data-testid="stDownloadButton"] button { border-radius:9px; font-weight:650; border-color:var(--jd-border); background:var(--jd-card-elevated); color:var(--jd-text); transition:border-color .15s ease, color .15s ease, transform .12s ease; }
        div[data-testid="stButton"] button[kind="primary"],
        div[data-testid="stFormSubmitButton"] button[kind="primary"] {
          color:#06131F; background:linear-gradient(135deg, var(--jd-cyan) 0%, var(--jd-teal) 100%); border-color:var(--jd-cyan);
        }
        div[data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
          border-color:var(--jd-cyan); color:var(--jd-cyan);
        }
        div[data-testid="stButton"] button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
          color:#04101A; filter:brightness(1.06);
        }
        [data-testid="stSelectbox"] input, [data-testid="stMultiSelect"] input { color:var(--jd-text); }
        [data-testid="stMetric"] { background:var(--jd-card); border:1px solid var(--jd-border); border-radius:12px; padding:12px 14px; }
        [data-testid="stMetric"] [data-testid="stMetricValue"] { font-variant-numeric:tabular-nums; color:var(--jd-text); }
        [data-testid="stAlert"] { border-radius:10px; }
        .jd-brand { display:flex; align-items:center; gap:11px; padding:0 3px 17px; border-bottom:1px solid var(--jd-border); margin-bottom:17px; }
        .jd-logo { width:40px; height:40px; border:1px solid rgba(56,189,248,0.42); border-radius:11px; background:linear-gradient(135deg, rgba(56,189,248,0.18), rgba(45,212,191,0.12)); display:grid; place-items:center; color:var(--jd-cyan); font-size:13px; font-weight:850; letter-spacing:.04em; box-shadow:0 4px 16px rgba(56,189,248,0.10); }
        .jd-brand-name { color:var(--jd-text); font-size:13px; font-weight:850; letter-spacing:.12em; }
        .jd-brand-sub { color:var(--jd-muted); font-size:9px; letter-spacing:.11em; text-transform:uppercase; margin-top:3px; }
        .jd-topline { display:flex; justify-content:space-between; align-items:center; color:var(--jd-muted); font-size:10px; letter-spacing:.13em; text-transform:uppercase; margin:1px 0 16px; }
        .jd-topline strong { color:var(--jd-cyan); font-weight:750; }
        .jd-title { color:var(--jd-text); font-family:Inter, 'Segoe UI', sans-serif; font-size:clamp(27px,3vw,36px); font-weight:760; letter-spacing:-.035em; line-height:1.14; margin:0 0 6px; }
        .jd-subtitle { color:var(--jd-soft); font-size:13px; line-height:1.55; margin:0 0 17px; }
        .jd-banner { display:flex; align-items:flex-start; gap:10px; padding:11px 14px; border:1px solid rgba(245,158,11,0.35); border-radius:10px; background:linear-gradient(90deg, rgba(245,158,11,0.10), rgba(17,28,48,0.85)); color:#FDE68A; font-size:11px; line-height:1.55; margin:0 0 17px; }
        .jd-banner-dot { flex:0 0 7px; width:7px; height:7px; margin-top:4px; border-radius:50%; background:var(--jd-warning); box-shadow:0 0 8px rgba(245,158,11,0.7); }
        .jd-kpi { min-height:112px; position:relative; overflow:hidden; padding:15px 16px 13px; border:1px solid var(--jd-border); border-radius:13px; background:linear-gradient(180deg, var(--jd-card-elevated) 0%, var(--jd-card) 100%); transition:border-color .15s ease; }
        .jd-kpi:hover { border-color:rgba(56,189,248,0.38); }
        .jd-kpi:before { content:''; position:absolute; inset:0 auto 0 0; width:3px; background:var(--jd-cyan); }
        .jd-kpi.teal:before { background:var(--jd-teal); }
        .jd-kpi.warning:before { background:var(--jd-warning); }
        .jd-kpi.critical:before { background:var(--jd-critical); }
        .jd-kpi-label { color:var(--jd-muted); font-size:9px; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
        .jd-kpi-value { color:var(--jd-text); font-size:29px; line-height:1.15; font-weight:760; margin:11px 0 5px; font-variant-numeric:tabular-nums; overflow-wrap:break-word; word-break:normal; }
        .jd-kpi-value.compact { font-size:20px; line-height:1.25; }
        .jd-kpi-note { color:#8FA2B8; font-size:10px; }
        .jd-section { margin:27px 0 13px; }
        .jd-eyebrow { color:var(--jd-cyan); font-size:9px; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
        .jd-section-title { color:var(--jd-text); font-size:21px; font-weight:720; letter-spacing:-.02em; margin:5px 0 4px; }
        .jd-section-copy { color:var(--jd-muted); font-size:11px; line-height:1.55; }
        .jd-panel-title { color:#DCE7F3; font-size:12px; font-weight:750; margin:0; }
        .jd-chip { display:inline-block; padding:4px 9px; border-radius:99px; background:rgba(56,189,248,0.12); color:var(--jd-cyan); border:1px solid rgba(56,189,248,0.32); font-size:9px; font-weight:750; letter-spacing:.06em; text-transform:uppercase; }
        .jd-source { color:#7E92AA; font-size:10px; }
        .jd-footer { border-top:1px solid var(--jd-border); margin-top:30px; padding-top:12px; color:#7E92AA; font-size:10px; }
        @media (max-width: 800px) {
          .block-container { padding:1.2rem 1rem 2.5rem; }
          .jd-kpi { min-height:100px; padding:13px; }
          .jd-kpi-value { font-size:25px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label, value, note, accent="cyan"):
    raw_value = str(value)
    label, value, note = map(html.escape, (str(label), raw_value, str(note)))
    accent = accent if accent in {"cyan", "teal", "warning", "critical"} else "cyan"
    size_class = " compact" if len(raw_value) > 12 else ""
    st.markdown(
        f'<div class="jd-kpi {accent}"><div class="jd-kpi-label">{label}</div>'
        f'<div class="jd-kpi-value{size_class}">{value}</div><div class="jd-kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def _section(eyebrow, title, description):
    parts = (eyebrow, title, description)
    safe = [html.escape(str(part)) for part in parts]
    st.markdown(
        f'<div class="jd-section"><div class="jd-eyebrow">{safe[0]}</div>'
        f'<div class="jd-section-title">{safe[1]}</div>'
        f'<div class="jd-section-copy">{safe[2]}</div></div>',
        unsafe_allow_html=True,
    )


def _chart_layout(fig, height=320):
    fig.update_layout(
        height=height,
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font={"color": COLORS["muted"], "family": "Inter, Segoe UI, sans-serif", "size": 11},
        margin={"l": 10, "r": 12, "t": 20, "b": 10},
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": COLORS["muted"]}},
        hoverlabel={"bgcolor": COLORS["sidebar"], "bordercolor": COLORS["border"], "font": {"color": COLORS["text"]}},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=COLORS["border"], tickfont_color=COLORS["muted"])
    fig.update_yaxes(showgrid=True, gridcolor="#1C2B42", zeroline=False, linecolor=COLORS["border"], tickfont_color=COLORS["muted"])
    return fig


def _show_chart(fig, key, height=320):
    _chart_layout(fig, height)
    st.plotly_chart(fig, key=key, width="stretch", config={"displayModeBar": False})


def _empty_state(message="No records match the selected filters."):
    st.info(message)


def _render_page_header(page):
    descriptions = {
        "Executive overview": ("CONTROL ROOM", "A prevention-first view of recurring service issues."),
        "Complaint analytics": ("SERVICE SIGNALS", "Explore complaint volume, resolution status, and reopen patterns."),
        "Emerging trend alerts": ("EARLY REVIEW SIGNALS", "Find district and service combinations rising against the prior equal-length window."),
        "India Complaint Map": ("NATIONAL GEOGRAPHY", "Explore synthetic complaint concentrations across sourced Indian district boundaries."),
        "Root-cause intelligence": ("AI ASSISTED REVIEW", "Use complaint evidence to form reviewable, explicitly unverified hypotheses."),
        "Recurring patterns": ("PATTERN MONITOR", "Inspect statistically similar complaints and the service contexts they share."),
        "District intelligence": ("GEOGRAPHIC ANALYSIS", "Compare district-level workload and recurrence without invented map coordinates."),
        "Preventive action center": ("ACTION WORKBENCH", "Turn recurring signals into traceable, evidence-linked follow-up proposals."),
        "Intervention tracker": ("FOLLOW-THROUGH", "Record action owners, due dates, implementation status, and follow-up signals."),
        "Evaluation lab": ("QUALITY EVALUATION", "Compare detected clusters with reviewer-labeled complaint pairs."),
        "About JAN-DRISHTI": ("SYSTEM NOTES", "How this prototype finds patterns and where human review remains essential."),
    }
    eyebrow, description = descriptions[page]
    st.markdown(
        f'<div class="jd-topline"><span><strong>JAN-DRISHTI</strong> / {html.escape(page)}</span>'
        '<span class="jd-chip">Synthetic data · Decision support</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<h1 class="jd-title">{html.escape(page)}</h1>', unsafe_allow_html=True)
    st.markdown(f'<p class="jd-subtitle">{html.escape(description)}</p>', unsafe_allow_html=True)


def _render_demo_notice():
    st.markdown(
        '<div class="jd-banner"><span class="jd-banner-dot"></span><span>'
        '<strong>Demonstration data.</strong> All complaints are synthetic. '
        'Similarity and priority are review aids; Gemini causes are hypotheses, not verified findings.</span></div>',
        unsafe_allow_html=True,
    )


def _format_percent(part, total):
    return f"{(100 * part / total):.1f}%" if total else "0.0%"


def _figure_bar(data, x, y, color=None, title=None, horizontal=False, color_map=None):
    if horizontal:
        fig = px.bar(data, x=x, y=y, color=color, orientation="h", title=title,
                     color_discrete_map=color_map, color_discrete_sequence=COLOR_SEQUENCE)
    else:
        fig = px.bar(data, x=x, y=y, color=color, title=title,
                     color_discrete_map=color_map, color_discrete_sequence=COLOR_SEQUENCE)
    fig.update_layout(title={"text": title, "x": 0.02, "xanchor": "left", "font": {"size": 13, "color": COLORS["text"]}} if title else None)
    return fig


def _make_sidebar(complaints):
    with st.sidebar:
        st.markdown(
            '<div class="jd-brand"><div class="jd-logo">JD</div><div>'
            '<div class="jd-brand-name">JAN-DRISHTI</div>'
            '<div class="jd-brand-sub">Grievance intelligence</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### WORKSPACE")
        if "_nav_target" in st.session_state:
            st.session_state["workspace_page"] = st.session_state.pop("_nav_target")
        page = st.radio(
            "Dashboard section",
            NAV_ITEMS,
            label_visibility="collapsed",
            key="workspace_page",
        )
        st.divider()
        st.markdown("##### GLOBAL FILTERS")
        st.caption("Filters apply across the dashboard. Leave State and District blank for all locations.")
        states = sorted(state for state in complaints["state"].dropna().unique().tolist() if state != "Unknown")
        st.session_state.setdefault("filter_states", [])
        st.session_state.setdefault("filter_districts", [])
        if "Madhya Pradesh" in states:
            preset_cols = st.columns(2, gap="small")
            with preset_cols[0]:
                if st.button(
                    "MP 181 focus",
                    width="stretch",
                    help="Filter to Madhya Pradesh (CM Helpline 181 pilot context)",
                ):
                    st.session_state["filter_states"] = ["Madhya Pradesh"]
                    st.session_state["filter_districts"] = []
            with preset_cols[1]:
                if st.button(
                    "All India",
                    width="stretch",
                    help="Clear state and district filters",
                ):
                    st.session_state["filter_states"] = []
                    st.session_state["filter_districts"] = []
        selected_states = st.multiselect(
            "State / union territory",
            states,
            placeholder="All states and union territories",
            key="filter_states",
        )
        state_scope = complaints.loc[complaints["state"].isin(selected_states)] if selected_states else complaints
        districts = sorted((state_scope["district"].astype(str) + " · " + state_scope["state"].astype(str)).dropna().unique().tolist())
        st.session_state["filter_districts"] = [
            d for d in st.session_state.get("filter_districts", []) if d in districts
        ]
        departments = sorted(complaints["department"].dropna().unique().tolist())
        categories = sorted(complaints["category"].dropna().unique().tolist())
        statuses = ["Open", "Resolved", "Other"]
        selected_districts = st.multiselect(
            "District",
            districts,
            placeholder="All districts in selected scope",
            key="filter_districts",
        )
        selected_departments = st.multiselect("Department", departments, default=departments, key="filter_departments")
        selected_categories = st.multiselect("Category", categories, default=categories, key="filter_categories")
        selected_statuses = st.multiselect("Complaint status", statuses, default=statuses, key="filter_statuses")

        valid_dates = complaints["registered_at"].dropna()
        if valid_dates.empty:
            today = pd.Timestamp.now().date()
            default_dates = (today, today)
            min_date = max_date = today
        else:
            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()
            default_dates = (min_date, max_date)
        selected_dates = st.date_input(
            "Registration window",
            value=default_dates,
            min_value=min_date,
            max_value=max_date,
            key="filter_dates",
        )
        if isinstance(selected_dates, (tuple, list)):
            selected_values = [value for value in selected_dates if value is not None]
            if len(selected_values) >= 2:
                selected_dates = (selected_values[0], selected_values[1])
            elif len(selected_values) == 1:
                # Streamlit returns a one-item tuple while a range is being
                # selected. Treat it as a single-day range until the end date
                # is chosen rather than nesting the tuple for pandas.Timestamp.
                selected_dates = (selected_values[0], selected_values[0])
            else:
                selected_dates = default_dates
        elif selected_dates is None:
            selected_dates = default_dates
        else:
            selected_dates = (selected_dates, selected_dates)
        st.divider()
        st.markdown(
            f'<div class="jd-source">DATA<br><strong>{len(complaints):,}</strong> synthetic demonstration complaints</div>',
            unsafe_allow_html=True,
        )
    return page, selected_states, selected_districts, selected_departments, selected_categories, selected_statuses, selected_dates


def _render_kpis(complaints, patterns):
    total = len(complaints)
    opened = int(complaints["_status"].eq("Open").sum())
    resolved = int(complaints["_status"].eq("Resolved").sum())
    reopened = int(complaints["_reopened"].sum())
    cols = st.columns(4, gap="small")
    with cols[0]:
        _metric_card("Total complaints", f"{total:,}", "In the selected reporting window", "cyan")
    with cols[1]:
        _metric_card("Open complaints", f"{opened:,}", f"{_format_percent(opened, total)} of filtered records", "warning")
    with cols[2]:
        _metric_card("Reopened complaints", f"{reopened:,}", f"{_format_percent(reopened, total)} of filtered records", "critical")
    with cols[3]:
        _metric_card("Recurring patterns", f"{len(patterns):,}", "Clusters with at least two filtered complaints", "teal")
    cols = st.columns(3, gap="small")
    with cols[0]:
        _metric_card("Resolution rate", _format_percent(resolved, total), "Resolved or closed within filtered records", "teal")
    with cols[1]:
        _metric_card("Reopened share", _format_percent(reopened, total), "A resolution-quality signal", "warning")
    if total:
        leading_district = complaints.groupby(["state", "district"]).size().sort_values(ascending=False).index[0]
        district = f"{leading_district[1]}, {leading_district[0]}"
    else:
        district = "—"
    with cols[2]:
        _metric_card("Most affected district", district, "Highest filtered complaint volume", "cyan")


def _render_overview(complaints, patterns):
    _render_kpis(complaints, patterns)
    if complaints.empty:
        _empty_state()
        return
    alert_preview = build_trend_alerts(complaints)
    if not alert_preview.empty:
        top = alert_preview.iloc[0]
        st.info(
            f"Trend review signal: {top['category']} · {top['department']} in "
            f"{top['district']}, {top['state']} has {top['recent_count']} complaints in the latest "
            f"30 days vs {top['baseline_count']} in the prior window. Open Emerging trend alerts to review all signals."
        )
    _section("CURRENT SIGNALS", "Where attention is building", "Complaint distribution and status mix for the selected scope.")
    left, right = st.columns([1.05, 0.95], gap="medium")
    with left:
        district_counts = complaints.groupby(["state", "district"], as_index=False).size().rename(columns={"size": "Complaints"}).sort_values("Complaints")
        district_counts["District"] = district_counts["district"] + " · " + district_counts["state"]
        fig = _figure_bar(district_counts, x="Complaints", y="District", title="Complaints by district", horizontal=True)
        _show_chart(fig, "overview-district")
    with right:
        status_counts = complaints["_status"].value_counts().rename_axis("Status").reset_index(name="Complaints")
        fig = px.pie(status_counts, names="Status", values="Complaints", hole=0.68,
                     color="Status", color_discrete_map=STATUS_COLORS)
        fig.update_traces(textposition="inside", textinfo="percent", hovertemplate="%{label}<br>%{value:,} complaints<extra></extra>")
        fig.update_layout(title={"text": "Complaint status mix", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}}, showlegend=True,
                          legend={"orientation": "h", "y": -0.12})
        _show_chart(fig, "overview-status")

    left, right = st.columns([1.05, 0.95], gap="medium")
    with left:
        dated = complaints.dropna(subset=["registered_at"]).copy()
        if dated.empty:
            _empty_state("No valid registration dates are available for a trend chart.")
        else:
            dated["Month"] = dated["registered_at"].dt.to_period("M").dt.to_timestamp()
            trend = dated.groupby("Month", as_index=False).size().rename(columns={"size": "Complaints"})
            fig = px.line(trend, x="Month", y="Complaints", markers=True)
            fig.update_traces(line={"color": COLORS["cyan"], "width": 2.5}, marker={"color": COLORS["teal"], "size": 7})
            fig.update_layout(title={"text": "Monthly complaint trend", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}})
            _show_chart(fig, "overview-trend")
    with right:
        if patterns.empty:
            _empty_state("No recurring patterns match these filters.")
        else:
            dept_counts = patterns.groupby("department", as_index=False)["total_complaints"].sum().rename(columns={"total_complaints": "Cases in patterns"}).sort_values("Cases in patterns")
            fig = _figure_bar(dept_counts, x="Cases in patterns", y="department", title="Cases in recurring patterns", horizontal=True)
            _show_chart(fig, "overview-pattern-departments")

    top_district_row = complaints.groupby(["state", "district"]).size().sort_values(ascending=False).index[0]
    top_district = f"{top_district_row[1]}, {top_district_row[0]}"
    top_department = complaints["department"].value_counts().index[0]
    st.markdown(
        f'<div class="jd-footer">Highest complaint volume in this view: <strong>{html.escape(top_district)}</strong> · '
        f'Most represented department: <strong>{html.escape(top_department)}</strong>. '
        'Attention score is a transparent sorting aid, not an official severity rating.</div>',
        unsafe_allow_html=True,
    )


def _render_complaint_analytics(complaints):
    _section("COMPLAINT ANALYTICS", "Service delivery signals", "Interactive views update with the state, district, department, category, status, and date filters.")
    if complaints.empty:
        _empty_state()
        return

    row_a = st.columns(2, gap="medium")
    with row_a[0]:
        by_dept = complaints.groupby("department", as_index=False).size().rename(columns={"size": "Complaints"}).sort_values("Complaints")
        _show_chart(_figure_bar(by_dept, "Complaints", "department", title="Complaints by department", horizontal=True), "analytics-department")
    with row_a[1]:
        by_category = complaints.groupby("category", as_index=False).size().rename(columns={"size": "Complaints"}).sort_values("Complaints")
        _show_chart(_figure_bar(by_category, "Complaints", "category", title="Complaints by category", horizontal=True), "analytics-category")

    row_b = st.columns(2, gap="medium")
    with row_b[0]:
        status_by_district = complaints.groupby(["state", "district", "_status"], as_index=False).size().rename(columns={"size": "Complaints", "_status": "Status"})
        status_by_district["District"] = status_by_district["district"] + " · " + status_by_district["state"]
        fig = px.bar(status_by_district, x="District", y="Complaints", color="Status", barmode="group", color_discrete_map=STATUS_COLORS)
        fig.update_layout(title={"text": "Open vs resolved by district", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}}, xaxis_title="District · state")
        _show_chart(fig, "analytics-status-district")
    with row_b[1]:
        reopened_by_district = complaints.groupby(["state", "district"], as_index=False).agg(
            Complaints=("complaint_id", "nunique"), Reopened=("_reopened", "sum")
        )
        reopened_by_district["Reopened rate"] = (100 * reopened_by_district["Reopened"] / reopened_by_district["Complaints"].replace(0, 1)).round(1)
        reopened_by_district["District"] = reopened_by_district["district"] + " · " + reopened_by_district["state"]
        fig = px.bar(reopened_by_district.sort_values("Reopened rate"), x="District", y="Reopened rate", color="Reopened rate",
                     color_continuous_scale=["#1E4E68", COLORS["cyan"], COLORS["critical"]], hover_data=["Reopened", "Complaints"])
        fig.update_layout(title={"text": "Reopened complaint analysis", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}}, xaxis_title="District · state", yaxis_title="Reopened rate (%)", coloraxis_showscale=False)
        _show_chart(fig, "analytics-reopened")

    dated = complaints.dropna(subset=["registered_at"]).copy()
    if dated.empty:
        _empty_state("No valid dates are available for monthly analysis.")
    else:
        dated["Month"] = dated["registered_at"].dt.to_period("M").dt.to_timestamp()
        trend = dated.groupby("Month", as_index=False).agg(
            Complaints=("complaint_id", "nunique"), Reopened=("_reopened", "sum")
        )
        trend_long = trend.melt("Month", var_name="Measure", value_name="Count")
        fig = px.line(trend_long, x="Month", y="Count", color="Measure", markers=True,
                      color_discrete_map={"Complaints": COLORS["cyan"], "Reopened": COLORS["warning"]})
        fig.update_layout(title={"text": "Monthly complaint and reopen trend", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}})
        _show_chart(fig, "analytics-monthly", height=350)


def _show_pattern_analysis(result):
    st.markdown("##### AI hypothesis · officer review required")
    st.write(result.get("pattern_summary", ""))
    st.markdown("**Likely systemic failure / possible causes**")
    st.write(result.get("possible_causes", ""))
    st.markdown("**Supporting evidence**")
    st.write(result.get("evidence", ""))
    st.markdown("**Preventive intervention**")
    st.write(result.get("recommended_action", ""))
    st.caption(f"Confidence: {result.get('confidence', 'Low')} · Hypothesis only; validate before acting.")


def _show_complaint_analysis(result):
    st.markdown("##### Individual complaint assessment")
    fields = [
        ("Suspected root cause", "root_cause"),
        ("Supporting evidence", "evidence"),
        ("Affected public service", "affected_service"),
        ("Recurring issue possibility", "recurring_pattern"),
        ("Recommended preventive action", "recommended_action"),
    ]
    for label, key in fields:
        st.markdown(f"**{label}**")
        st.write(result.get(key, ""))
    st.caption(f"Confidence: {result.get('confidence', 'Low')} · Hypothesis only; verify against records.")


def _show_gemini_error(error):
    message = str(error).lower()
    if "api key is missing" in message:
        st.error("Gemini is not configured. Add GEMINI_API_KEY to the local .env file or Streamlit secrets.")
    elif isinstance(error, json.JSONDecodeError):
        st.error("Gemini returned a response the dashboard could not parse. Retry the assessment.")
    elif isinstance(error, APIError):
        st.error("Gemini is temporarily unavailable or rejected the request. Retry in a moment.")
    else:
        st.error("Gemini could not complete a valid assessment. Retry the request or check the app logs.")


def _snapshot_key(version, object_id):
    return f"{hash(version)}:{object_id}"


def _location_search_controls(
    frame: pd.DataFrame,
    *,
    key_prefix: str,
    search_columns: tuple[str, ...],
    search_placeholder: str,
) -> pd.DataFrame:
    """Render shared State -> District -> Text search controls for fast record lookup."""
    state_key = f"{key_prefix}_state"
    district_key = f"{key_prefix}_district"
    search_key = f"{key_prefix}_search"

    states = sorted(
        {
            str(val).strip()
            for val in frame.get("state", pd.Series(dtype=str)).dropna()
            if str(val).strip()
        }
    )
    state_options = ["All states", *states]
    if st.session_state.get(state_key) not in state_options:
        st.session_state[state_key] = "All states"

    col_state, col_district, col_search = st.columns([1.0, 1.0, 1.3], gap="small")
    with col_state:
        chosen_state = st.selectbox("Filter by state", state_options, key=state_key)

    state_scoped = filter_records_by_location_and_query(frame, state=chosen_state)
    districts = sorted(
        {
            str(val).strip()
            for val in state_scoped.get("district", pd.Series(dtype=str)).dropna()
            if str(val).strip()
        }
    )
    district_options = ["All districts", *districts]
    if st.session_state.get(district_key) not in district_options:
        st.session_state[district_key] = "All districts"

    with col_district:
        chosen_district = st.selectbox("Filter by district", district_options, key=district_key)
    with col_search:
        query = st.text_input(
            "Search ID, category, locality, or text",
            placeholder=search_placeholder,
            key=search_key,
        )

    return filter_records_by_location_and_query(
        state_scoped,
        district=chosen_district,
        query=query,
        search_columns=search_columns,
    )


def _render_root_cause(complaints, patterns, memberships, version):
    _section("ROOT-CAUSE INTELLIGENCE", "Review evidence with AI assistance", "Filter by state, district, or keyword to find a complaint or pattern quickly. Gemini runs only when requested.")
    if "_pending_root_cause_mode" in st.session_state:
        st.session_state["root_cause_mode"] = st.session_state.pop("_pending_root_cause_mode")
    if "_pending_pattern_id" in st.session_state:
        pending_pid = str(st.session_state.pop("_pending_pattern_id"))
        st.session_state["rc_pattern_state"] = "All states"
        st.session_state["rc_pattern_district"] = "All districts"
        st.session_state["rc_pattern_search"] = ""
        st.session_state["pattern_ai_selector"] = pending_pid

    mode = st.radio(
        "Review mode",
        ["Individual complaint", "Recurring pattern"],
        horizontal=True,
        label_visibility="collapsed",
        key="root_cause_mode",
    )

    if mode == "Individual complaint":
        if complaints.empty:
            _empty_state("No complaints match the current filters.")
        else:
            matched_complaints = _location_search_controls(
                complaints,
                key_prefix="rc_complaint",
                search_columns=("complaint_id", "category", "department", "locality", "description_clean"),
                search_placeholder="e.g. BBMP-212, pothole, water...",
            )
            if matched_complaints.empty:
                _empty_state("No complaints match that state, district, or search filter.")
            else:
                complaint_lookup = {
                    str(row["complaint_id"]): row
                    for row in matched_complaints.to_dict(orient="records")
                }
                complaint_ids = list(complaint_lookup)
                selected_complaint_id = st.selectbox(
                    f"Select a complaint ({len(complaint_ids):,} matching)",
                    complaint_ids,
                    format_func=lambda value: (
                        f"{value} · {complaint_lookup[value]['district']}, {complaint_lookup[value]['state']} · "
                        f"{complaint_lookup[value]['category']} · {str(complaint_lookup[value]['description_clean'])[:48]}"
                    ),
                    key="individual_complaint_selector",
                )
                complaint = complaint_lookup[selected_complaint_id]
                with st.container(border=True):
                    st.markdown(f"**{complaint['department']} · {complaint['category']}**")
                    st.caption(f"{complaint['district']}, {complaint['state']} · {complaint['locality']} · {complaint['registered_at']}")
                    st.text(redact_sensitive_text(str(complaint["description_clean"])))
                    analysis_key = _snapshot_key(version, f"complaint:{selected_complaint_id}")
                    ai_consent = st.checkbox(
                        "I confirm I’m authorized to send this redacted complaint excerpt and its department/category to Google Gemini for analysis.",
                        key=f"ai-consent-{analysis_key}",
                    )
                    if st.button("Analyze complaint with Gemini", type="primary", disabled=not ai_consent, key=f"analyze-complaint-{analysis_key}"):
                        try:
                            with st.spinner("Reviewing complaint evidence with Gemini…"):
                                result = analyze_complaint(complaint)
                        except (APIError, ValueError, json.JSONDecodeError) as error:
                            _show_gemini_error(error)
                        else:
                            st.session_state.setdefault("complaint_analyses", {})[analysis_key] = result
                    cached = st.session_state.get("complaint_analyses", {}).get(analysis_key)
                    if cached:
                        st.divider()
                        _show_complaint_analysis(cached)

    else:
        if patterns.empty:
            _empty_state("No recurring patterns remain after applying the current filters.")
        else:
            sorted_patterns = patterns.sort_values(["priority_score", "total_complaints"], ascending=[False, False])
            matched_patterns = _location_search_controls(
                sorted_patterns,
                key_prefix="rc_pattern",
                search_columns=("pattern_id", "category", "department", "locality"),
                search_placeholder="e.g. PAT-, Streetlight, Bhopal...",
            )
            if matched_patterns.empty:
                _empty_state("No recurring patterns match that state, district, or search filter.")
            else:
                lookup = {str(row["pattern_id"]): row for row in matched_patterns.to_dict(orient="records")}
                pattern_ids = list(lookup)
                selected_pattern_id = st.selectbox(
                    f"Select a recurring pattern ({len(pattern_ids):,} matching)",
                    pattern_ids,
                    format_func=lambda value: (
                        f"{lookup[value]['district']}, {lookup[value].get('state', 'Unknown')} · "
                        f"{lookup[value]['category']} / {lookup[value]['locality']} · {lookup[value]['total_complaints']} complaints"
                    ),
                    key="pattern_ai_selector",
                )
                pattern = lookup[selected_pattern_id]
                examples = representative_examples(selected_pattern_id, memberships, complaints)
                analysis_key = _snapshot_key(version, f"pattern:{selected_pattern_id}")
                with st.container(border=True):
                    info, evidence = st.columns([0.95, 1.05], gap="large")
                    with info:
                        st.markdown(f"**{pattern['department']} · {pattern['category']}**")
                        st.caption(f"{pattern['district']}, {pattern.get('state', 'Unknown')} · {pattern['locality']}")
                        st.write(f"{int(pattern['total_complaints']):,} complaints · {int(pattern['open_count']):,} open · {int(pattern['reopened_count']):,} reopened")
                        st.caption(f"Observed {pattern['first_seen']} to {pattern['last_seen']} · lexical similarity {pattern['similarity_score']:.2f}")
                    with evidence:
                        st.markdown("**Representative evidence**")
                        if examples:
                            for excerpt in examples:
                                st.text(redact_sensitive_text(excerpt))
                        else:
                            st.caption("No complaint excerpts match the current filters.")
                    ai_consent = st.checkbox(
                        "I confirm I’m authorized to send these screened excerpts and aggregate counts to Google Gemini for analysis.",
                        key=f"ai-consent-{analysis_key}",
                    )
                    if st.button("Analyze recurring pattern with Gemini", type="primary", disabled=not ai_consent, key=f"analyze-pattern-{analysis_key}"):
                        try:
                            with st.spinner("Assessing the pattern and its evidence with Gemini…"):
                                result = analyze_pattern(pattern, examples=examples)
                        except (APIError, ValueError, json.JSONDecodeError) as error:
                            _show_gemini_error(error)
                        else:
                            st.session_state.setdefault("pattern_analyses", {})[analysis_key] = result
                    cached = st.session_state.get("pattern_analyses", {}).get(analysis_key)
                    if cached:
                        st.divider()
                        _show_pattern_analysis(cached)
                        feedback = get_feedback(selected_pattern_id)
                        if feedback:
                            st.markdown("**Latest officer response**")
                            st.write(f"Decision: {feedback['decision']}")
                            if feedback.get("cause_hypothesis"):
                                st.write(f"Root-cause review: {feedback.get('cause_review', 'Not reviewed')} · {feedback['cause_hypothesis']}")
                            if feedback.get("officer_action"):
                                st.write(f"Recorded action: {feedback['officer_action']}")
                            if feedback.get("rationale"):
                                st.caption(f"Rationale: {feedback['rationale']}")
                            st.caption(f"Saved {feedback['updated_at']} (UTC)")
                        with st.form(f"officer-response-{selected_pattern_id}"):
                            cause_reviews = sorted(CAUSE_REVIEW_STATUSES)
                            current_cause_review = feedback.get("cause_review", "Not reviewed") if feedback else "Not reviewed"
                            cause_review = st.selectbox(
                                "Review the AI root-cause hypothesis",
                                cause_reviews,
                                index=cause_reviews.index(current_cause_review) if current_cause_review in cause_reviews else 0,
                            )
                            cause_hypothesis = st.text_area(
                                "Root-cause hypothesis to retain (optional)",
                                value=feedback.get("cause_hypothesis", cached.get("possible_causes", "")) if feedback else cached.get("possible_causes", ""),
                                max_chars=1200,
                            )
                            decisions = sorted(DECISIONS)
                            decision = st.selectbox("Officer response", decisions, index=decisions.index(feedback["decision"]) if feedback and feedback["decision"] in DECISIONS else 0)
                            revised_action = st.text_area("Revised intervention (required when edited)", value=feedback.get("officer_action", "") if feedback and feedback.get("decision") == "Edited" else "", max_chars=1000)
                            rationale = st.text_area("Review note (optional; no personal details)", value=feedback.get("rationale", "") if feedback else "", max_chars=1000)
                            owner = st.text_input("Action owner or team", value=feedback.get("owner", "") if feedback else "", max_chars=120)
                            due_date = st.text_input("Due date (YYYY-MM-DD, optional)", value=feedback.get("due_date", "") if feedback else "")
                            statuses = sorted(INTERVENTION_STATUSES)
                            current_status = feedback.get("status", "Proposed") if feedback else "Proposed"
                            status = st.selectbox("Implementation status", statuses, index=statuses.index(current_status) if current_status in statuses else 0)
                            outcome_notes = st.text_area("Implementation / follow-up outcome (optional; no personal details)", value=feedback.get("outcome_notes", "") if feedback else "", max_chars=1000)
                            count_known = st.checkbox(
                                "Follow-up repeat complaint count is known",
                                value=feedback.get("follow_up_repeat_count") is not None if feedback else False,
                            )
                            follow_up_repeat_count = st.number_input(
                                "Repeat complaints in follow-up window",
                                min_value=0,
                                step=1,
                                value=int(feedback.get("follow_up_repeat_count") or 0) if feedback else 0,
                                disabled=not count_known,
                            )
                            submitted = st.form_submit_button("Save officer response", type="primary")
                        if submitted:
                            try:
                                save_feedback(
                                    selected_pattern_id,
                                    decision,
                                    cached["recommended_action"],
                                    revised_action,
                                    rationale,
                                    owner=owner,
                                    due_date=due_date,
                                    status=status,
                                    outcome_notes=outcome_notes,
                                    follow_up_repeat_count=int(follow_up_repeat_count) if count_known else None,
                                    cause_hypothesis=cause_hypothesis,
                                    cause_review=cause_review,
                                )
                            except ValueError as error:
                                st.error(str(error))
                            else:
                                st.success("Officer response saved locally.")
                                st.rerun()


def _render_patterns(patterns):
    _section("RECURRING PATTERNS", "Signals that merit review", "Patterns are formed from complaint text and service/location context. A repeated cluster does not prove a shared root cause.")
    if patterns.empty:
        _empty_state("No recurring clusters contain at least two complaints under the selected filters.")
        return
    max_cases = int(pd.to_numeric(patterns["total_complaints"], errors="coerce").max())
    top_left, top_right = st.columns([1, 1])
    with top_left:
        if max_cases <= 2:
            min_cases = 2
            st.caption("All visible clusters contain exactly two complaints.")
        else:
            min_cases = st.slider("Minimum complaints in cluster", 2, max_cases, 2)
    with top_right:
        sort_by = st.selectbox("Sort patterns by", ["Attention index", "Complaint volume", "Reopened rate", "Most recent"])
    visible = patterns.loc[patterns["total_complaints"].ge(min_cases)].copy()
    sort_column = {
        "Attention index": "priority_score",
        "Complaint volume": "total_complaints",
        "Reopened rate": "reopened_rate",
        "Most recent": "last_seen",
    }[sort_by]
    visible = visible.sort_values(sort_column, ascending=False, na_position="last")
    st.caption(f"{len(visible):,} clusters in this view · Attention index is a relative sorting aid, not a risk rating.")
    display_cols = ["priority_score", "department", "category", "state", "district", "locality", "total_complaints", "open_count", "reopened_count", "reopened_rate", "first_seen", "last_seen", "similarity_score"]
    if "demo_issue_label" in visible:
        display_cols.insert(5, "demo_issue_label")
    st.dataframe(
        visible[display_cols],
        width="stretch",
        hide_index=True,
        height=500,
        column_config={
            "priority_score": st.column_config.ProgressColumn("Attention index", min_value=0, max_value=100, format="%.1f"),
            "demo_issue_label": st.column_config.TextColumn("Synthetic QA label", help="Generated demo label only; not used to form the text clusters."),
            "total_complaints": st.column_config.NumberColumn("Complaints", format="%d"),
            "open_count": st.column_config.NumberColumn("Open", format="%d"),
            "reopened_count": st.column_config.NumberColumn("Reopened", format="%d"),
            "reopened_rate": st.column_config.NumberColumn("Reopened rate", format="%.1f%%"),
            "similarity_score": st.column_config.NumberColumn("Text similarity", format="%.2f"),
        },
    )
    st.download_button(
        "Export filtered patterns as CSV",
        to_safe_csv_bytes(visible[display_cols]),
        file_name="jan-drishti-recurring-patterns.csv",
        mime="text/csv",
        width="content",
    )
    st.markdown(
        '<div class="jd-footer">A statistical cluster is an investigative lead. '
        'AI explanations and generator labels must not be treated as verified causes.</div>',
        unsafe_allow_html=True,
    )


def _render_districts(complaints, patterns):
    _section("DISTRICT INTELLIGENCE", "Compare service pressure by district", "District comparisons respect state boundaries. Open India Complaint Map for the sourced district geography.")
    if complaints.empty:
        _empty_state()
        return
    district_metrics = complaints.groupby(["state", "district"], as_index=False).agg(
        Complaints=("complaint_id", "nunique"),
        Open=("_status", lambda values: int(values.eq("Open").sum())),
        Reopened=("_reopened", "sum"),
        Resolved=("_status", lambda values: int(values.eq("Resolved").sum())),
    )
    district_metrics["Reopened rate"] = (100 * district_metrics["Reopened"] / district_metrics["Complaints"].replace(0, 1)).round(1)
    district_metrics["Resolution rate"] = (100 * district_metrics["Resolved"] / district_metrics["Complaints"].replace(0, 1)).round(1)
    district_metrics["District"] = district_metrics["district"] + " · " + district_metrics["state"]
    a, b = st.columns(2, gap="medium")
    with a:
        fig = px.bar(district_metrics.sort_values("Complaints"), x="Complaints", y="District", orientation="h", color="Complaints", color_continuous_scale=["#1E4E68", COLORS["cyan"]], hover_data=["Open", "Reopened", "Reopened rate"])
        fig.update_layout(title={"text": "Complaint volume by district", "x": .02, "font": {"size": 13, "color": COLORS["text"]}}, coloraxis_showscale=False)
        _show_chart(fig, "district-volume")
    with b:
        long = district_metrics.melt(id_vars=["state", "district", "District"], value_vars=["Open", "Reopened"], var_name="Signal", value_name="Complaint count")
        fig = px.bar(long, x="District", y="Complaint count", color="Signal", barmode="group", color_discrete_map={"Open": COLORS["warning"], "Reopened": COLORS["critical"]})
        fig.update_layout(title={"text": "Open and reopened by district", "x": .02, "font": {"size": 13, "color": COLORS["text"]}})
        _show_chart(fig, "district-open-reopened")
    st.dataframe(
        district_metrics,
        width="stretch",
        hide_index=True,
        column_config={"Reopened rate": st.column_config.NumberColumn(format="%.1f%%"), "Resolution rate": st.column_config.NumberColumn(format="%.1f%%")},
    )
    if not patterns.empty:
        _section("DISTRICT PATTERNS", "Recurring clusters by district", "These counts use the filtered complaint membership, not synthetic root-cause labels.")
        pattern_district = patterns.groupby(["state", "district"], as_index=False).agg(
            Patterns=("pattern_id", "nunique"),
            Complaints_in_patterns=("total_complaints", "sum"),
            Reopened=("reopened_count", "sum"),
        ).rename(columns={"Complaints_in_patterns": "Complaints in patterns"})
        pattern_district["District"] = pattern_district["district"] + " · " + pattern_district["state"]
        _show_chart(_figure_bar(pattern_district, "Patterns", "District", title="Detected patterns by district"), "district-patterns")
    if "issue_group" in complaints.columns:
        st.caption("The following generated issue labels are synthetic QA fields, not verified classifications.")
        issue_counts = complaints.groupby(["state", "district", "issue_group"], as_index=False).size().rename(columns={"size": "Complaints"})
        if not issue_counts.empty:
            st.dataframe(issue_counts.sort_values("Complaints", ascending=False), width="stretch", hide_index=True)


def _map_event_district(event, markers):
    """Return the district key from a selected Plotly point, if available."""
    try:
        points = event.selection.points
    except (AttributeError, TypeError):
        return None
    for point in reversed(points or []):
        customdata = point.get("customdata")
        if customdata and len(customdata) and customdata[0] in set(markers["district_key"]):
            return customdata[0]
        index = point.get("point_index", point.get("pointNumber"))
        if index is not None and 0 <= int(index) < len(markers):
            return str(markers.iloc[int(index)]["district_key"])
    return None


def _render_india_map(complaints, patterns, district_catalog, map_geojson):
    _section(
        "INDIA COMPLAINT MAP",
        "Complaint concentration by district",
        "Map marks aggregate synthetic complaints at approximate district centroids. They do not represent individual addresses.",
    )
    if complaints.empty:
        _empty_state("No complaints match the current state, district, department, category, status, and date filters.")
        return

    mapped, unmatched = attach_district_geography(complaints, district_catalog)
    if mapped.empty:
        _empty_state("No selected complaints match a district in the local boundary reference. Unmatched locations are listed below.")
        if not unmatched.empty:
            unmatched_summary = unmatched.groupby(["state", "district"], as_index=False).size().rename(columns={"size": "Complaints"})
            st.dataframe(unmatched_summary, width="stretch", hide_index=True)
        return

    map_mode = st.radio(
        "Map measure",
        list(MAP_MODES),
        horizontal=True,
        key="india_map_measure",
    )
    metrics = aggregate_map_metrics(mapped, patterns)
    measure, measure_label = MAP_MODES[map_mode]

    total_mapped = int(mapped["complaint_id"].nunique())
    district_count = int(mapped["district_key"].nunique())
    top_district = metrics.sort_values([measure, "complaints"], ascending=False).iloc[0]
    top_category = mapped["category"].value_counts()
    top_category_label = top_category.index[0] if not top_category.empty else "—"
    open_count = int(mapped["_status"].eq("Open").sum())

    metric_columns = st.columns(5, gap="small")
    with metric_columns[0]:
        _metric_card("Mapped complaints", f"{total_mapped:,}", "Synthetic records in current filters", "cyan")
    with metric_columns[1]:
        _metric_card("Districts represented", f"{district_count:,}", "With a verified district match", "teal")
    with metric_columns[2]:
        _metric_card("Highest map value", f"{top_district['district']}, {top_district['state']}", f"{int(top_district[measure]):,} · {measure_label.lower()}", "warning")
    with metric_columns[3]:
        _metric_card("Top category", top_category_label, "Most common in mapped complaints", "cyan")
    with metric_columns[4]:
        _metric_card("Open complaints", f"{open_count:,}", "Across mapped districts", "critical")

    clicked_key = _map_event_district(
        st.session_state.get("india_map_plot", {}),
        metrics.loc[metrics[measure].gt(0)].reset_index(drop=True),
    )
    marker_frame = metrics.loc[metrics[measure].gt(0)].reset_index(drop=True)
    marker_keys = marker_frame["district_key"].tolist()
    if clicked_key in marker_keys:
        st.session_state["india_map_district_focus"] = clicked_key
    if marker_keys and st.session_state.get("india_map_district_focus") not in marker_keys:
        default_key = marker_frame.sort_values([measure, "complaints"], ascending=False).iloc[0]["district_key"]
        st.session_state["india_map_district_focus"] = default_key
    selected_key = st.session_state.get("india_map_district_focus") if marker_keys else None

    fig, _ = build_india_map(map_geojson, metrics, map_mode, selected_key)
    map_event = st.plotly_chart(
        fig,
        key="india_map_plot",
        width="stretch",
        on_select="rerun",
        selection_mode="points",
        config={"displayModeBar": False},
        alt="India district boundary map with complaint counts aggregated at approximate district centroids.",
    )
    clicked_key = _map_event_district(map_event, marker_frame)
    if clicked_key in marker_keys and clicked_key != selected_key:
        st.session_state["india_map_district_focus"] = clicked_key
        st.rerun()

    if marker_keys:
        selected_key = st.selectbox(
            "Inspect a mapped district",
            marker_keys,
            index=marker_keys.index(selected_key) if selected_key in marker_keys else 0,
            format_func=lambda value: (
                f"{metrics.loc[metrics['district_key'].eq(value), 'district'].iloc[0]}, "
                f"{metrics.loc[metrics['district_key'].eq(value), 'state'].iloc[0]}"
            ),
            key="india_map_district_focus",
        )
        selected_metrics = metrics.loc[metrics["district_key"].eq(selected_key)].iloc[0]
        district_records = mapped.loc[mapped["district_key"].eq(selected_key)].copy()
        district_patterns = patterns.loc[
            patterns.get("state", pd.Series(index=patterns.index, dtype=str)).eq(selected_metrics["state"])
            & patterns.get("district", pd.Series(index=patterns.index, dtype=str)).eq(selected_metrics["district"])
        ] if not patterns.empty else patterns
        top_pattern = district_patterns.sort_values("total_complaints", ascending=False).head(1)
        recurring_issue = (
            f"{top_pattern.iloc[0]['category']} · {top_pattern.iloc[0]['department']}"
            if not top_pattern.empty
            else "No repeated text cluster in current filters"
        )
        category = district_records["category"].value_counts()
        department = district_records["department"].value_counts()
        reopened_rate = int(district_records["_reopened"].sum()) / max(len(district_records), 1) * 100

        st.markdown(f"#### {selected_metrics['district']}, {selected_metrics['state']}")
        st.caption("District-level view · marker position is approximate and must not be read as a household location.")
        detail_columns = st.columns(4, gap="small")
        with detail_columns[0]:
            _metric_card("Total complaints", f"{int(selected_metrics['complaints']):,}", "Current filtered records", "cyan")
        with detail_columns[1]:
            _metric_card("Open / reopened", f"{int(selected_metrics['open']):,} / {int(selected_metrics['reopened']):,}", "Status and quality signals", "warning")
        with detail_columns[2]:
            _metric_card("Reopened rate", f"{reopened_rate:.1f}%", "Within selected district records", "critical")
        with detail_columns[3]:
            _metric_card("Recurring patterns", f"{int(selected_metrics['patterns']):,}", "Detected text clusters", "teal")
        st.caption(
            f"Most common category: {category.index[0] if not category.empty else '—'} · "
            f"Top department: {department.index[0] if not department.empty else '—'} · "
            f"Most represented pattern: {recurring_issue}"
        )

        detail_columns = [
            "complaint_id", "state_geography", "district_geography", "department",
            "category", "issue_group", "_status", "registered_at",
        ]
        available = [column for column in detail_columns if column in district_records.columns]
        details = district_records.sort_values("registered_at", ascending=False)[available].head(30).rename(
            columns={
                "state_geography": "State",
                "district_geography": "District",
                "issue_group": "Synthetic issue label",
                "_status": "Status",
                "registered_at": "Complaint date",
            }
        )
        st.markdown("##### Complaint records in this district")
        st.dataframe(details, width="stretch", hide_index=True)
    elif map_mode == "Recurring patterns":
        st.info("No recurring pattern clusters are present in the selected filters. Choose another map measure to inspect complaints.")

    if not unmatched.empty:
        st.markdown("##### Unmatched locations")
        st.caption("These records are intentionally not placed on the map because their state/district could not be matched unambiguously.")
        unmatched_summary = unmatched.groupby(["state", "district"], as_index=False).size().rename(columns={"size": "Complaints"})
        st.dataframe(unmatched_summary, width="stretch", hide_index=True)
    st.caption("Boundary source: geoBoundaries India ADM2 (2021). Map locations are derived district centroids; no exact complaint addresses or citizen identifiers are shown.")


def _recommendation_action(category):
    return CATEGORY_ACTIONS.get(str(category), CATEGORY_ACTIONS["Other"])


def _jump_to_root_cause(pattern_id: str):
    st.session_state["workspace_page"] = "Root-cause intelligence"
    st.session_state["root_cause_mode"] = "Recurring pattern"
    st.session_state["rc_pattern_state"] = "All states"
    st.session_state["rc_pattern_district"] = "All districts"
    st.session_state["rc_pattern_search"] = ""
    st.session_state["pattern_ai_selector"] = pattern_id


def _render_action_center(patterns, version):
    _section("PREVENTIVE ACTION CENTER", "Turn repeat signals into follow-up", "Draft operational actions are category-based prompts. AI hypotheses appear only after an officer requests analysis.")
    if patterns.empty:
        _empty_state("No repeated patterns match the selected filters, so there are no action proposals to export.")
        return
    rows = []
    analysis_cache = st.session_state.get("pattern_analyses", {})
    for pattern in patterns.sort_values("priority_score", ascending=False).to_dict(orient="records"):
        pattern_id = str(pattern["pattern_id"])
        cache_key = _snapshot_key(version, f"pattern:{pattern_id}")
        analysis = analysis_cache.get(cache_key, {})
        score = float(pattern.get("priority_score", 0) or 0)
        priority = "High review priority" if score >= 60 else "Elevated attention" if score >= 40 else "Monitor"
        evidence = (
            f"{int(pattern['total_complaints'])} similar complaints; "
            f"{int(pattern['open_count'])} open; {int(pattern['reopened_count'])} reopened "
            f"({float(pattern['reopened_rate']):.1f}%); observed {pattern['first_seen']} to {pattern['last_seen']}"
        )
        rows.append({
            "Pattern ID": pattern_id,
            "Issue": f"{pattern['category']} · {pattern['locality']}",
            "State": pattern.get("state", "Unknown"),
            "District": pattern["district"],
            "Department": pattern["department"],
            "Review priority": priority,
            "Attention index": score,
            "Cause hypothesis (AI, if requested)": analysis.get("possible_causes", "Not assessed"),
            "Suggested preventive follow-up": analysis.get("recommended_action") or _recommendation_action(pattern["category"]),
            "Supporting evidence": evidence,
            "Action source": "Gemini hypothesis" if analysis else "Category-based draft",
        })
    recommendations = pd.DataFrame(rows)
    selected = st.selectbox(
        "Inspect a proposed follow-up",
        recommendations["Pattern ID"].tolist(),
        format_func=lambda value: (
            f"{recommendations.loc[recommendations['Pattern ID'].eq(value), 'Issue'].iloc[0]} · "
            f"{recommendations.loc[recommendations['Pattern ID'].eq(value), 'District'].iloc[0]}, "
            f"{recommendations.loc[recommendations['Pattern ID'].eq(value), 'State'].iloc[0]}"
        ),
        key="action_pattern_selector",
    )
    item = recommendations.loc[recommendations["Pattern ID"].eq(selected)].iloc[0]
    with st.container(border=True):
        st.markdown(f"#### {item['Issue']}")
        st.caption(f"{item['Department']} · {item['District']}, {item['State']} · {item['Review priority']} · attention index {item['Attention index']:.1f}")
        st.markdown("**Supporting evidence**")
        st.write(item["Supporting evidence"])
        st.markdown("**Cause hypothesis**")
        st.write(item["Cause hypothesis (AI, if requested)"])
        st.markdown("**Suggested preventive follow-up**")
        st.write(item["Suggested preventive follow-up"])
        st.caption(f"Source: {item['Action source']}. Draft for officer review; not an automated instruction.")
        if item["Action source"] != "Gemini hypothesis":
            st.caption("Showing a category-based draft because no Gemini assessment has been run for this pattern yet.")
            st.button(
                "Analyze this pattern in Root-cause intelligence ->",
                type="primary",
                key="jump-root-cause",
                on_click=_jump_to_root_cause,
                args=(str(selected),),
            )
    st.download_button(
        "Export preventive action proposals as CSV",
        to_safe_csv_bytes(recommendations),
        file_name="jan-drishti-preventive-actions.csv",
        mime="text/csv",
        width="content",
    )
    st.caption("Attention index is a transparent ordering aid based on relative volume, reopen rate, open share, and recency. It is not a risk score.")


def _render_trend_alerts(complaints):
    _section(
        "EMERGING TREND ALERTS",
        "Review rising district and service signals",
        "Compares the latest 30 days in the data with the previous 30 days. A signal is raised for a new group with at least two complaints or a 50% increase with at least two recent complaints.",
    )
    alerts = build_trend_alerts(complaints)
    if alerts.empty:
        _empty_state("No groups crossed the current review thresholds in this date window.")
        st.caption("These thresholds are simple demo rules. They do not account for seasonality or statistical significance.")
        return
    st.info(
        f"{len(alerts):,} district/service groups crossed the review threshold. "
        f"Compared {alerts.iloc[0]['window_start']}–{alerts.iloc[0]['window_end']} "
        "with the previous 30-day window. Review the supporting counts before taking action."
    )
    display = alerts.rename(
        columns={
            "state": "State",
            "district": "District",
            "department": "Department",
            "category": "Category",
            "baseline_count": "Previous window",
            "recent_count": "Recent window",
            "change_percent": "Change (%)",
            "alert_reason": "Signal",
            "window_start": "Recent start",
            "window_end": "Recent end",
        }
    )
    st.dataframe(display, width="stretch", hide_index=True)
    st.download_button(
        "Export trend review signals as CSV",
        to_safe_csv_bytes(display),
        file_name="jan-drishti-trend-review-signals.csv",
        mime="text/csv",
    )
    st.caption("Alerts are review prompts, not risk scores, verified causes, or automated instructions.")


def _render_intervention_tracker(patterns):
    _section(
        "INTERVENTION TRACKER",
        "Follow actions through to review",
        "Each pattern stores its latest officer decision and follow-through record in the local SQLite database.",
    )
    records = list_feedback()
    if not records:
        _empty_state("No officer decisions have been recorded yet. Review a pattern in Root-cause intelligence to create a tracked action.")
        return
    frame = pd.DataFrame(records)
    if not patterns.empty:
        context_columns = [
            column for column in ("pattern_id", "state", "district", "department", "category", "total_complaints")
            if column in patterns.columns
        ]
        frame = frame.merge(patterns[context_columns].drop_duplicates("pattern_id"), on="pattern_id", how="left")
    summary = summarize_intervention_metrics(records)
    closure_display = (
        f"{summary['action_closure_rate']:.1f}%"
        if summary["action_closure_rate"] is not None
        else "—"
    )
    cause_display = (
        f"{summary['cause_acceptance_rate']:.1f}%"
        if summary["cause_acceptance_rate"] is not None
        else "—"
    )
    decision_display = (
        f"{summary['decision_acceptance_rate']:.1f}%"
        if summary["decision_acceptance_rate"] is not None
        else "—"
    )
    metric_cols = st.columns(5, gap="small")
    with metric_cols[0]:
        _metric_card("Tracked interventions", f"{summary['tracked_count']:,}", "Officer-reviewed pattern records", "cyan")
    with metric_cols[1]:
        _metric_card("Action closure rate", closure_display, f"{summary['closed_count']} completed or closed", "teal")
    with metric_cols[2]:
        _metric_card(
            "Root-cause acceptance",
            cause_display,
            f"{summary['supported_causes_count']} supported of {summary['reviewed_causes_count']} reviewed",
            "teal",
        )
    with metric_cols[3]:
        _metric_card(
            "Action plan acceptance",
            decision_display,
            f"{summary['accepted_decisions_count']} accepted or edited",
            "cyan",
        )
    with metric_cols[4]:
        _metric_card(
            "Overdue actions",
            f"{summary['overdue_count']:,}",
            "Active records past due date",
            "critical" if summary["overdue_count"] else "warning",
        )
    display_columns = [
        "pattern_id", "state", "district", "department", "category", "decision",
        "cause_review", "cause_hypothesis", "owner", "due_date", "status",
        "follow_up_repeat_count", "outcome_notes", "updated_at",
    ]
    display_columns = [column for column in display_columns if column in frame.columns]
    display = frame[display_columns].rename(
        columns={
            "pattern_id": "Pattern ID", "state": "State", "district": "District",
            "department": "Department", "category": "Category", "decision": "Officer decision",
            "cause_review": "Cause review", "cause_hypothesis": "Reviewed cause hypothesis",
            "owner": "Action owner", "due_date": "Due date", "status": "Action status",
            "follow_up_repeat_count": "Repeat complaints at follow-up",
            "outcome_notes": "Outcome / follow-up note", "updated_at": "Last updated (UTC)",
        }
    )
    st.dataframe(display, width="stretch", hide_index=True)
    record_lookup = {str(record["pattern_id"]): record for record in records}
    selected_pattern = st.selectbox(
        "Update intervention follow-up",
        list(record_lookup),
        format_func=lambda value: f"{value} · {record_lookup[value].get('status', 'Proposed')} · {record_lookup[value].get('owner') or 'No owner'}",
        key="tracked-intervention-selector",
    )
    selected_record = record_lookup[selected_pattern]
    with st.form(f"update-tracked-intervention-{selected_pattern}"):
        decisions = sorted(DECISIONS)
        current_decision = selected_record.get("decision", decisions[0])
        decision = st.selectbox("Officer decision", decisions, index=decisions.index(current_decision) if current_decision in decisions else 0)
        revised_action = st.text_area("Revised action (required if edited)", value=selected_record.get("officer_action", "") or "", max_chars=1000)
        rationale = st.text_area("Review note", value=selected_record.get("rationale", "") or "", max_chars=1000)
        cause_reviews = sorted(CAUSE_REVIEW_STATUSES)
        current_cause_review = selected_record.get("cause_review", "Not reviewed")
        cause_review = st.selectbox("Root-cause review", cause_reviews, index=cause_reviews.index(current_cause_review) if current_cause_review in cause_reviews else 0)
        cause_hypothesis = st.text_area("Reviewed cause hypothesis", value=selected_record.get("cause_hypothesis", "") or "", max_chars=1200)
        owner = st.text_input("Action owner or team", value=selected_record.get("owner", "") or "", max_chars=120)
        due_date = st.text_input("Due date (YYYY-MM-DD, optional)", value=selected_record.get("due_date", "") or "")
        statuses = sorted(INTERVENTION_STATUSES)
        current_status = selected_record.get("status", "Proposed")
        status = st.selectbox("Implementation status", statuses, index=statuses.index(current_status) if current_status in statuses else 0)
        outcome_notes = st.text_area("Implementation / follow-up outcome", value=selected_record.get("outcome_notes", "") or "", max_chars=1000)
        count_known = st.checkbox(
            "Follow-up repeat complaint count is known",
            value=selected_record.get("follow_up_repeat_count") is not None,
            key=f"tracker-count-known-{selected_pattern}",
        )
        repeat_count = st.number_input(
            "Repeat complaints in follow-up window",
            min_value=0,
            step=1,
            value=int(selected_record.get("follow_up_repeat_count") or 0),
            disabled=not count_known,
            key=f"tracker-repeat-count-{selected_pattern}",
        )
        update_submitted = st.form_submit_button("Save intervention follow-up", type="primary")
    if update_submitted:
        try:
            save_feedback(
                selected_pattern,
                decision,
                str(selected_record.get("recommended_action", "")),
                revised_action,
                rationale,
                owner=owner,
                due_date=due_date,
                status=status,
                outcome_notes=outcome_notes,
                follow_up_repeat_count=int(repeat_count) if count_known else None,
                cause_hypothesis=cause_hypothesis,
                cause_review=cause_review,
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.success("Intervention follow-up updated.")
            st.rerun()
    st.download_button(
        "Export intervention tracker as CSV",
        to_safe_csv_bytes(display),
        file_name="jan-drishti-intervention-tracker.csv",
        mime="text/csv",
    )
    st.caption("The local database is not encrypted or shared across hosted instances. Use a persistent volume for a hackathon demo; use approved managed storage for any real pilot.")


def _render_evaluation_lab(memberships, complaints):
    _section(
        "EVALUATION LAB",
        "Measure pattern quality against reviewer labels",
        "Upload a CSV of manually reviewed complaint pairs. Related means the reviewers agree the pair describes the same underlying service issue.",
    )
    st.warning("Evaluation is only as trustworthy as its human labels. Use de-identified records and report language-specific results; this upload is evaluated in memory and is not saved by the app.")
    template = pd.DataFrame(
        columns=["complaint_id_a", "complaint_id_b", "is_related", "language"]
    )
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
    def show_scores(summary, by_language):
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

    if st.button("Evaluate bundled synthetic demo labels", key="evaluate-synthetic-demo"):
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
            st.warning("These labels come from the demo generator's synthetic issue_group field. This is a workflow demonstration, not evidence of real-world accuracy.")
            show_scores(summary, by_language)

    uploaded = st.file_uploader("Upload reviewer-labeled pairs", type=["csv"], key="evaluation-pairs-upload")
    if uploaded is None:
        st.info("No evaluation file uploaded. Include both positive and negative examples for meaningful precision and recall.")
        return
    try:
        labeled_pairs = pd.read_csv(uploaded, dtype=str)
        summary, by_language = evaluate_labeled_pairs(
            memberships,
            labeled_pairs,
            known_complaint_ids=set(complaints["complaint_id"].astype(str)),
        )
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not evaluate this file: {error}")
        return
    show_scores(summary, by_language)


def _render_about(complaints, patterns):
    _section("ABOUT THE SYSTEM", "A decision-support prototype", "JAN-DRISHTI is designed to help teams find repeat service issues and investigate prevention opportunities.")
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
        "All bundled complaint records are synthetic. Similar text does not establish a shared cause. "
        "Priority is a relative sorting index, not a severity rating. AI outputs are hypotheses and must be checked against source records."
    )
    st.markdown("### P1 alignment & pilot measures")
    st.markdown(
        "- **Target context:** Built for CM Helpline 181 & line departments (with a one-click **MP 181 focus** preset in the sidebar).\n"
        "- **Repeat-prevention focus:** Tracks reopened share, 30-day emerging trend alerts, root-cause acceptance, action closure rate, and follow-up repeat counts.\n"
        "- **Guardrails:** No automated adverse action against complainants or officers; basic PII/location screening before optional Gemini analysis; explicit human confirmation required."
    )
    st.markdown("### Current filtered scope")
    st.write(f"{len(complaints):,} complaints · {len(patterns):,} recurring clusters")
    st.write("The India Complaint Map uses sourced district boundaries and approximate district centroids, never randomized complaint coordinates.")
    st.write("The review database is local to this app instance; hosted storage may not persist across restarts.")


def _validate_inputs(complaints, patterns, memberships):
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


def main():
    st.set_page_config(
        page_title="JAN-DRISHTI | Grievance Intelligence",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme()
    missing_files = [path.name for path in (COMPLAINTS_FILE, PATTERNS_FILE, MEMBERSHIP_FILE) if not path.exists()]
    if missing_files:
        st.error(f"Required analysis files are missing: {', '.join(missing_files)}")
        st.code("python -m src.data_generator\npython -m src.preprocessing\npython -m src.pattern_detector", language="powershell")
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
    filtered_patterns = aggregate_filtered_patterns(patterns_source, memberships, filtered_complaints)
    filtered_patterns = add_priority_score(filtered_patterns)

    _render_page_header(page)
    if page == "Executive overview":
        _render_overview(filtered_complaints, filtered_patterns)
    elif page == "Complaint analytics":
        _render_complaint_analytics(filtered_complaints)
    elif page == "Emerging trend alerts":
        alert_scope = filter_complaints(
            complaints,
            districts,
            departments,
            categories,
            statuses,
            None,
            states=states,
        )
        _render_trend_alerts(alert_scope)
    elif page == "India Complaint Map":
        district_catalog, map_geojson = load_dashboard_geography(version)
        _render_india_map(filtered_complaints, filtered_patterns, district_catalog, map_geojson)
    elif page == "Root-cause intelligence":
        _render_root_cause(filtered_complaints, filtered_patterns, memberships, version)
    elif page == "Recurring patterns":
        _render_patterns(filtered_patterns)
    elif page == "District intelligence":
        _render_districts(filtered_complaints, filtered_patterns)
    elif page == "Preventive action center":
        _render_action_center(filtered_patterns, version)
    elif page == "Intervention tracker":
        _render_intervention_tracker(filtered_patterns)
    elif page == "Evaluation lab":
        _render_evaluation_lab(memberships, complaints)
    else:
        _render_about(filtered_complaints, filtered_patterns)
    st.markdown(
        '<div class="jd-footer">JAN-DRISHTI · Public service grievance intelligence · '
        'Synthetic demonstration data · Human review required</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

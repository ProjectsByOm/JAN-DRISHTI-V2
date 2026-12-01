"""Theme palette, accessible CSS injection, and reusable Plotly/HTML helpers."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


COLORS: dict[str, str] = {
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

COLOR_SEQUENCE: list[str] = [
    COLORS["cyan"],
    COLORS["teal"],
    "#818CF8",
    COLORS["warning"],
    "#34D399",
    COLORS["critical"],
]

STATUS_COLORS: dict[str, str] = {
    "Open": COLORS["warning"],
    "Resolved": COLORS["teal"],
    "Other": COLORS["muted"],
}

PAGE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "Executive overview": ("CONTROL ROOM", "A prevention-first view of recurring service issues."),
    "Complaint analytics": ("SERVICE SIGNALS", "Explore complaint volume, resolution status, and reopen patterns."),
    "Emerging trend alerts": ("EARLY REVIEW SIGNALS", "Find district and service combinations rising against the prior equal-length window."),
    "India Complaint Map": ("NATIONAL GEOGRAPHY", "Explore complaint concentrations across sourced Indian district boundaries."),
    "Root-cause intelligence": ("AI ASSISTED REVIEW", "Use complaint evidence to form reviewable, explicitly unverified hypotheses."),
    "Recurring patterns": ("PATTERN MONITOR", "Inspect statistically similar complaints and the service contexts they share."),
    "District intelligence": ("GEOGRAPHIC ANALYSIS", "Compare district-level workload and recurrence without invented map coordinates."),
    "Preventive action center": ("ACTION WORKBENCH", "Turn recurring signals into traceable, evidence-linked follow-up proposals."),
    "Intervention tracker": ("FOLLOW-THROUGH", "Record action owners, due dates, implementation status, and follow-up signals."),
    "Evaluation lab": ("QUALITY EVALUATION", "Compare detected clusters with reviewer-labeled complaint pairs."),
    "About JAN-DRISHTI": ("SYSTEM NOTES", "How this prototype finds patterns and where human review remains essential."),
}


def inject_theme() -> None:
    """Inject the unified Civic Command dark theme and accessible focus styles."""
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
        :focus-visible { outline:2px solid var(--jd-cyan) !important; outline-offset:2px !important; }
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


def metric_card(label: object, value: object, note: object, accent: str = "cyan") -> None:
    """Render an accessible KPI metric card with consistent accent styling."""
    raw_value = str(value)
    safe_label, safe_value, safe_note = map(html.escape, (str(label), raw_value, str(note)))
    accent_class = accent if accent in {"cyan", "teal", "warning", "critical"} else "cyan"
    size_class = " compact" if len(raw_value) > 12 else ""
    aria = html.escape(f"{label}: {raw_value}. {note}")
    st.markdown(
        f'<div class="jd-kpi {accent_class}" role="region" aria-label="{aria}">'
        f'<div class="jd-kpi-label">{safe_label}</div>'
        f'<div class="jd-kpi-value{size_class}">{safe_value}</div>'
        f'<div class="jd-kpi-note">{safe_note}</div></div>',
        unsafe_allow_html=True,
    )


def section_header(eyebrow: object, title: object, description: object) -> None:
    """Render a section heading block with eyebrow label and descriptive copy."""
    safe = [html.escape(str(part)) for part in (eyebrow, title, description)]
    st.markdown(
        f'<div class="jd-section"><div class="jd-eyebrow">{safe[0]}</div>'
        f'<div class="jd-section-title">{safe[1]}</div>'
        f'<div class="jd-section-copy">{safe[2]}</div></div>',
        unsafe_allow_html=True,
    )


def chart_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    """Apply consistent dark chart styling and gridlines."""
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


def show_chart(fig: go.Figure, key: str, height: int = 320) -> None:
    """Format and display a Plotly chart."""
    chart_layout(fig, height)
    st.plotly_chart(fig, key=key, width="stretch", config={"displayModeBar": False})


def empty_state(message: str = "No records match the selected filters.") -> None:
    """Display a uniform empty-state notice."""
    st.info(message)


def render_page_header(page: str) -> None:
    """Render the page breadcrumb, title, and subtitle."""
    eyebrow, description = PAGE_DESCRIPTIONS[page]
    st.markdown(
        f'<div class="jd-topline"><span><strong>JAN-DRISHTI</strong> / {html.escape(page)}</span>'
        f'<span class="jd-chip">{html.escape(eyebrow)} · Decision support</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<h1 class="jd-title">{html.escape(page)}</h1>', unsafe_allow_html=True)
    st.markdown(f'<p class="jd-subtitle">{html.escape(description)}</p>', unsafe_allow_html=True)


def format_percent(part: float | int, total: float | int) -> str:
    """Format a safe percentage string."""
    return f"{(100 * part / total):.1f}%" if total else "0.0%"


def figure_bar(
    data: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    title: str | None = None,
    horizontal: bool = False,
    color_map: dict[Any, str] | None = None,
) -> go.Figure:
    """Create a styled Plotly bar chart."""
    fig = px.bar(
        data,
        x=x,
        y=y,
        color=color,
        orientation="h" if horizontal else "v",
        title=title,
        color_discrete_map=color_map,
        color_discrete_sequence=COLOR_SEQUENCE,
    )
    if title:
        fig.update_layout(title={"text": title, "x": 0.02, "xanchor": "left", "font": {"size": 13, "color": COLORS["text"]}})
    return fig

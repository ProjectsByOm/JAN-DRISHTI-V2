"""Overview, analytics, trend alerts, pattern monitor, districts, and India map views."""

from __future__ import annotations

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from src.export_utils import to_safe_csv_bytes
from src.geography import attach_district_geography
from src.map_view import MAP_MODES, aggregate_map_metrics, build_india_map
from src.trend_alerts import build_trend_alerts
from src.ui.theme import (
    COLORS,
    STATUS_COLORS,
    empty_state,
    figure_bar,
    format_percent,
    metric_card,
    section_header,
    show_chart,
)


def render_kpis(complaints: pd.DataFrame, patterns: pd.DataFrame) -> None:
    """Render top-level complaint and pattern KPI cards."""
    total = len(complaints)
    opened = int(complaints["_status"].eq("Open").sum())
    resolved = int(complaints["_status"].eq("Resolved").sum())
    reopened = int(complaints["_reopened"].sum())
    cols = st.columns(4, gap="small")
    with cols[0]:
        metric_card("Total complaints", f"{total:,}", "In the selected reporting window", "cyan")
    with cols[1]:
        metric_card("Open complaints", f"{opened:,}", f"{format_percent(opened, total)} of filtered records", "warning")
    with cols[2]:
        metric_card("Reopened complaints", f"{reopened:,}", f"{format_percent(reopened, total)} of filtered records", "critical")
    with cols[3]:
        metric_card("Recurring patterns", f"{len(patterns):,}", "Clusters with at least two filtered complaints", "teal")

    cols = st.columns(3, gap="small")
    with cols[0]:
        metric_card("Resolution rate", format_percent(resolved, total), "Resolved or closed within filtered records", "teal")
    with cols[1]:
        metric_card("Reopened share", format_percent(reopened, total), "A resolution-quality signal", "warning")
    if total:
        leading_district = complaints.groupby(["state", "district"]).size().sort_values(ascending=False).index[0]
        district = f"{leading_district[1]}, {leading_district[0]}"
    else:
        district = "—"
    with cols[2]:
        metric_card("Most affected district", district, "Highest filtered complaint volume", "cyan")


def render_overview(complaints: pd.DataFrame, patterns: pd.DataFrame) -> None:
    """Render the Executive overview dashboard page."""
    render_kpis(complaints, patterns)
    if complaints.empty:
        empty_state()
        return

    alert_preview = build_trend_alerts(complaints)
    sla_breaches = (
        patterns.loc[patterns["sla_flag"].eq("Exceeds reference SLA")]
        if not patterns.empty and "sla_flag" in patterns.columns
        else patterns.iloc[0:0]
    )
    if not alert_preview.empty:
        top = alert_preview.iloc[0]
        st.info(
            f"Trend review signal: {top['category']} · {top['department']} in "
            f"{top['district']}, {top['state']} has {top['recent_count']} complaints in the latest "
            f"30 days vs {top['baseline_count']} in the prior window. Open Emerging trend alerts to review all signals."
        )
    if not sla_breaches.empty:
        top_sla = sla_breaches.sort_values(["priority_score", "open_count"], ascending=[False, False]).iloc[0]
        st.warning(
            f"Reference SLA watch: {len(sla_breaches):,} recurring pattern(s) exceed configured reference SLA windows "
            f"(highest priority: {top_sla['category']} in {top_sla['district']}, {top_sla['state']} · "
            f"{int(top_sla['cluster_span_days'])}d span vs {int(top_sla['sla_days'])}d reference)."
        )

    section_header("CURRENT SIGNALS", "Where attention is building", "Complaint distribution and status mix for the selected scope.")
    left, right = st.columns([1.05, 0.95], gap="medium")
    with left:
        district_counts = complaints.groupby(["state", "district"], as_index=False).size().rename(columns={"size": "Complaints"}).sort_values("Complaints")
        district_counts["District"] = district_counts["district"] + " · " + district_counts["state"]
        fig = figure_bar(district_counts, x="Complaints", y="District", title="Complaints by district", horizontal=True)
        show_chart(fig, "overview-district")
    with right:
        status_counts = complaints["_status"].value_counts().rename_axis("Status").reset_index(name="Complaints")
        fig = px.pie(
            status_counts,
            names="Status",
            values="Complaints",
            hole=0.68,
            color="Status",
            color_discrete_map=STATUS_COLORS,
        )
        fig.update_traces(textposition="inside", textinfo="percent", hovertemplate="%{label}<br>%{value:,} complaints<extra></extra>")
        fig.update_layout(
            title={"text": "Complaint status mix", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}},
            showlegend=True,
            legend={"orientation": "h", "y": -0.12},
        )
        show_chart(fig, "overview-status")

    left, right = st.columns([1.05, 0.95], gap="medium")
    with left:
        dated = complaints.dropna(subset=["registered_at"]).copy()
        if dated.empty:
            empty_state("No valid registration dates are available for a trend chart.")
        else:
            dated["Month"] = dated["registered_at"].dt.to_period("M").dt.to_timestamp()
            trend = dated.groupby("Month", as_index=False).size().rename(columns={"size": "Complaints"})
            fig = px.line(trend, x="Month", y="Complaints", markers=True)
            fig.update_traces(line={"color": COLORS["cyan"], "width": 2.5}, marker={"color": COLORS["teal"], "size": 7})
            fig.update_layout(title={"text": "Monthly complaint trend", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}})
            show_chart(fig, "overview-trend")
    with right:
        if patterns.empty:
            empty_state("No recurring patterns match these filters.")
        else:
            dept_counts = patterns.groupby("department", as_index=False)["total_complaints"].sum().rename(columns={"total_complaints": "Cases in patterns"}).sort_values("Cases in patterns")
            fig = figure_bar(dept_counts, x="Cases in patterns", y="department", title="Cases in recurring patterns", horizontal=True)
            show_chart(fig, "overview-pattern-departments")

    top_district_row = complaints.groupby(["state", "district"]).size().sort_values(ascending=False).index[0]
    top_district = f"{top_district_row[1]}, {top_district_row[0]}"
    top_department = complaints["department"].value_counts().index[0]
    st.markdown(
        f'<div class="jd-footer">Highest complaint volume in this view: <strong>{html.escape(top_district)}</strong> · '
        f'Most represented department: <strong>{html.escape(top_department)}</strong>. '
        'Attention score is a transparent sorting aid, not an official severity rating.</div>',
        unsafe_allow_html=True,
    )


def render_complaint_analytics(complaints: pd.DataFrame) -> None:
    """Render department, category, reopen, and monthly complaint analytics."""
    section_header("COMPLAINT ANALYTICS", "Service delivery signals", "Interactive views update with the state, district, department, category, status, and date filters.")
    if complaints.empty:
        empty_state()
        return

    row_a = st.columns(2, gap="medium")
    with row_a[0]:
        by_dept = complaints.groupby("department", as_index=False).size().rename(columns={"size": "Complaints"}).sort_values("Complaints")
        show_chart(figure_bar(by_dept, "Complaints", "department", title="Complaints by department", horizontal=True), "analytics-department")
    with row_a[1]:
        by_category = complaints.groupby("category", as_index=False).size().rename(columns={"size": "Complaints"}).sort_values("Complaints")
        show_chart(figure_bar(by_category, "Complaints", "category", title="Complaints by category", horizontal=True), "analytics-category")

    row_b = st.columns(2, gap="medium")
    with row_b[0]:
        status_by_district = complaints.groupby(["state", "district", "_status"], as_index=False).size().rename(columns={"size": "Complaints", "_status": "Status"})
        status_by_district["District"] = status_by_district["district"] + " · " + status_by_district["state"]
        fig = px.bar(status_by_district, x="District", y="Complaints", color="Status", barmode="group", color_discrete_map=STATUS_COLORS)
        fig.update_layout(title={"text": "Open vs resolved by district", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}}, xaxis_title="District · state")
        show_chart(fig, "analytics-status-district")
    with row_b[1]:
        reopened_by_district = complaints.groupby(["state", "district"], as_index=False).agg(
            Complaints=("complaint_id", "nunique"), Reopened=("_reopened", "sum")
        )
        reopened_by_district["Reopened rate"] = (100 * reopened_by_district["Reopened"] / reopened_by_district["Complaints"].replace(0, 1)).round(1)
        reopened_by_district["District"] = reopened_by_district["district"] + " · " + reopened_by_district["state"]
        fig = px.bar(
            reopened_by_district.sort_values("Reopened rate"),
            x="District",
            y="Reopened rate",
            color="Reopened rate",
            color_continuous_scale=["#1E4E68", COLORS["cyan"], COLORS["critical"]],
            hover_data=["Reopened", "Complaints"],
        )
        fig.update_layout(
            title={"text": "Reopened complaint analysis", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}},
            xaxis_title="District · state",
            yaxis_title="Reopened rate (%)",
            coloraxis_showscale=False,
        )
        show_chart(fig, "analytics-reopened")

    dated = complaints.dropna(subset=["registered_at"]).copy()
    if dated.empty:
        empty_state("No valid dates are available for monthly analysis.")
    else:
        dated["Month"] = dated["registered_at"].dt.to_period("M").dt.to_timestamp()
        trend = dated.groupby("Month", as_index=False).agg(
            Complaints=("complaint_id", "nunique"), Reopened=("_reopened", "sum")
        )
        trend_long = trend.melt("Month", var_name="Measure", value_name="Count")
        fig = px.line(
            trend_long,
            x="Month",
            y="Count",
            color="Measure",
            markers=True,
            color_discrete_map={"Complaints": COLORS["cyan"], "Reopened": COLORS["warning"]},
        )
        fig.update_layout(title={"text": "Monthly complaint and reopen trend", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}})
        show_chart(fig, "analytics-monthly", height=350)


def render_trend_alerts(complaints: pd.DataFrame) -> None:
    """Render 30-day emerging trend alert table and CSV export."""
    section_header(
        "EMERGING TREND ALERTS",
        "Review rising district and service signals",
        "Compares the latest 30 days in the data with the previous 30 days. A signal is raised for a new group with at least two complaints or a 50% increase with at least two recent complaints.",
    )
    alerts = build_trend_alerts(complaints)
    if alerts.empty:
        empty_state("No groups crossed the current review thresholds in this date window.")
        st.caption("These thresholds are simple demo rules. They do not account for seasonality or statistical significance.")
        return

    cols = st.columns(4, gap="small")
    with cols[0]:
        metric_card("Trend alerts", f"{len(alerts):,}", f"Window {alerts['window_start'].iloc[0]} to {alerts['window_end'].iloc[0]}", "warning")
    with cols[1]:
        metric_card("Leading district", f"{alerts['district'].iloc[0]}, {alerts['state'].iloc[0]}", f"{int(alerts['recent_count'].iloc[0]):,} recent complaints", "cyan")
    with cols[2]:
        metric_card("New issue signals", f"{int(alerts['baseline_count'].eq(0).sum()):,}", "Zero complaints in the prior 30-day window", "critical")
    with cols[3]:
        avg_span = alerts["detection_span_days"].mean() if "detection_span_days" in alerts.columns else 0.0
        metric_card("Avg detection span", f"{avg_span:.1f} days", "Time from first to latest recent signal", "teal")

    display = alerts.rename(
        columns={
            "state": "State",
            "district": "District",
            "department": "Department",
            "category": "Category",
            "baseline_count": "Prior 30 days",
            "recent_count": "Recent 30 days",
            "change_percent": "Change (%)",
            "alert_reason": "Why flagged",
            "window_start": "Window start",
            "window_end": "Window end",
            "detection_span_days": "Detection span (days)",
        }
    )
    st.dataframe(display, width="stretch", hide_index=True)
    st.download_button(
        "Export trend alerts as CSV",
        to_safe_csv_bytes(display),
        file_name="jan-drishti-trend-alerts.csv",
        mime="text/csv",
    )
    st.caption("Trend alerts are early review signals anchored to the latest date in the filtered scope, not statistical significance tests.")


def render_patterns(patterns: pd.DataFrame) -> None:
    """Render the Recurring patterns explorer and export."""
    section_header("RECURRING PATTERNS", "Signals that merit review", "Patterns are formed from complaint text and service/location context. A repeated cluster does not prove a shared root cause.")
    if patterns.empty:
        empty_state("No recurring clusters contain at least two complaints under the selected filters.")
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

    display_cols = [
        "priority_score", "department", "category", "state", "district", "locality",
        "total_complaints", "open_count", "reopened_count", "reopened_rate",
        "sla_days", "cluster_span_days", "sla_flag",
        "first_seen", "last_seen", "similarity_score",
    ]
    if "demo_issue_label" in visible:
        display_cols.insert(5, "demo_issue_label")
    display_cols = [column for column in display_cols if column in visible.columns]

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
            "sla_days": st.column_config.NumberColumn("Ref SLA (days)", format="%d"),
            "cluster_span_days": st.column_config.NumberColumn("Cluster span (days)", format="%d"),
            "sla_flag": st.column_config.TextColumn("SLA status"),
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


def render_districts(complaints: pd.DataFrame, patterns: pd.DataFrame) -> None:
    """Render district-level comparison charts and tables."""
    section_header("DISTRICT INTELLIGENCE", "Compare service pressure by district", "District comparisons respect state boundaries. Open India Complaint Map for the sourced district geography.")
    if complaints.empty:
        empty_state()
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

    left, right = st.columns(2, gap="medium")
    with left:
        fig = px.bar(
            district_metrics.sort_values("Complaints"),
            x="Complaints",
            y="District",
            orientation="h",
            color="Complaints",
            color_continuous_scale=["#1E4E68", COLORS["cyan"]],
            hover_data=["Open", "Reopened", "Reopened rate"],
        )
        fig.update_layout(title={"text": "Complaint volume by district", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}}, coloraxis_showscale=False)
        show_chart(fig, "district-volume")
    with right:
        long = district_metrics.melt(id_vars=["state", "district", "District"], value_vars=["Open", "Reopened"], var_name="Signal", value_name="Complaint count")
        fig = px.bar(long, x="District", y="Complaint count", color="Signal", barmode="group", color_discrete_map={"Open": COLORS["warning"], "Reopened": COLORS["critical"]})
        fig.update_layout(title={"text": "Open and reopened by district", "x": 0.02, "font": {"size": 13, "color": COLORS["text"]}})
        show_chart(fig, "district-open-reopened")

    st.dataframe(
        district_metrics,
        width="stretch",
        hide_index=True,
        column_config={"Reopened rate": st.column_config.NumberColumn(format="%.1f%%"), "Resolution rate": st.column_config.NumberColumn(format="%.1f%%")},
    )
    if not patterns.empty:
        section_header("DISTRICT PATTERNS", "Recurring clusters by district", "These counts use the filtered complaint membership, not synthetic root-cause labels.")
        pattern_district = patterns.groupby(["state", "district"], as_index=False).agg(
            Patterns=("pattern_id", "nunique"),
            Complaints_in_patterns=("total_complaints", "sum"),
            Reopened=("reopened_count", "sum"),
        ).rename(columns={"Complaints_in_patterns": "Complaints in patterns"})
        pattern_district["District"] = pattern_district["district"] + " · " + pattern_district["state"]
        show_chart(figure_bar(pattern_district, "Patterns", "District", title="Detected patterns by district"), "district-patterns")
    if "issue_group" in complaints.columns:
        st.caption("The following generated issue labels are synthetic QA fields, not verified classifications.")
        issue_counts = complaints.groupby(["state", "district", "issue_group"], as_index=False).size().rename(columns={"size": "Complaints"})
        if not issue_counts.empty:
            st.dataframe(issue_counts.sort_values("Complaints", ascending=False), width="stretch", hide_index=True)


def _map_event_district(event: object, markers: pd.DataFrame) -> str | None:
    """Return the district key from a selected Plotly point, if available."""
    try:
        points = event.selection.points  # type: ignore[attr-defined]
    except (AttributeError, TypeError):
        return None
    for point in reversed(points or []):
        customdata = point.get("customdata")
        if customdata and len(customdata) and customdata[0] in set(markers["district_key"]):
            return str(customdata[0])
        index = point.get("point_index", point.get("pointNumber"))
        if index is not None and 0 <= int(index) < len(markers):
            return str(markers.iloc[int(index)]["district_key"])
    return None


def _render_district_drilldown(
    metrics: pd.DataFrame,
    mapped: pd.DataFrame,
    patterns: pd.DataFrame,
    marker_keys: list[str],
    selected_key: str | None,
) -> None:
    """Render district selector, KPI cards, and top complaint records for the selected district."""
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
    district_patterns = (
        patterns.loc[
            patterns.get("state", pd.Series(index=patterns.index, dtype=str)).eq(selected_metrics["state"])
            & patterns.get("district", pd.Series(index=patterns.index, dtype=str)).eq(selected_metrics["district"])
        ]
        if not patterns.empty
        else patterns
    )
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
        metric_card("Total complaints", f"{int(selected_metrics['complaints']):,}", "Current filtered records", "cyan")
    with detail_columns[1]:
        metric_card("Open / reopened", f"{int(selected_metrics['open']):,} / {int(selected_metrics['reopened']):,}", "Status and quality signals", "warning")
    with detail_columns[2]:
        metric_card("Reopened rate", f"{reopened_rate:.1f}%", "Within selected district records", "critical")
    with detail_columns[3]:
        metric_card("Recurring patterns", f"{int(selected_metrics['patterns']):,}", "Detected text clusters", "teal")
    st.caption(
        f"Most common category: {category.index[0] if not category.empty else '—'} · "
        f"Top department: {department.index[0] if not department.empty else '—'} · "
        f"Most represented pattern: {recurring_issue}"
    )

    detail_cols = [
        "complaint_id", "state_geography", "district_geography", "department",
        "category", "issue_group", "_status", "registered_at",
    ]
    available = [column for column in detail_cols if column in district_records.columns]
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


def render_india_map(
    complaints: pd.DataFrame,
    patterns: pd.DataFrame,
    district_catalog: pd.DataFrame,
    map_geojson: dict,
) -> None:
    """Render the India district-level choropleth and district drilldown."""
    section_header(
        "INDIA COMPLAINT MAP",
        "Complaint concentration by district",
        "Map marks aggregate complaints at approximate district centroids. They do not represent individual addresses.",
    )
    if complaints.empty:
        empty_state("No complaints match the current state, district, department, category, status, and date filters.")
        return

    mapped, unmatched = attach_district_geography(complaints, district_catalog)
    if mapped.empty:
        empty_state("No selected complaints match a district in the local boundary reference. Unmatched locations are listed below.")
        if not unmatched.empty:
            unmatched_summary = unmatched.groupby(["state", "district"], as_index=False).size().rename(columns={"size": "Complaints"})
            st.dataframe(unmatched_summary, width="stretch", hide_index=True)
        return

    map_mode = st.radio("Map measure", list(MAP_MODES), horizontal=True, key="india_map_measure")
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
        metric_card("Mapped complaints", f"{total_mapped:,}", "Records in current filters", "cyan")
    with metric_columns[1]:
        metric_card("Districts represented", f"{district_count:,}", "With a verified district match", "teal")
    with metric_columns[2]:
        metric_card("Highest map value", f"{top_district['district']}, {top_district['state']}", f"{int(top_district[measure]):,} · {measure_label.lower()}", "warning")
    with metric_columns[3]:
        metric_card("Top category", top_category_label, "Most common in mapped complaints", "cyan")
    with metric_columns[4]:
        metric_card("Open complaints", f"{open_count:,}", "Across mapped districts", "critical")

    marker_frame = metrics.loc[metrics[measure].gt(0)].reset_index(drop=True)
    clicked_key = _map_event_district(st.session_state.get("india_map_plot", {}), marker_frame)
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
        _render_district_drilldown(metrics, mapped, patterns, marker_keys, selected_key)
    elif map_mode == "Recurring patterns":
        st.info("No recurring pattern clusters are present in the selected filters. Choose another map measure to inspect complaints.")

    if not unmatched.empty:
        st.markdown("##### Unmatched locations")
        st.caption("These records are intentionally not placed on the map because their state/district could not be matched unambiguously.")
        unmatched_summary = unmatched.groupby(["state", "district"], as_index=False).size().rename(columns={"size": "Complaints"})
        st.dataframe(unmatched_summary, width="stretch", hide_index=True)
    st.caption("Boundary source: geoBoundaries India ADM2 (2021). Map locations are derived district centroids; no exact complaint addresses or citizen identifiers are shown.")

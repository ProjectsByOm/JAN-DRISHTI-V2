"""District-level complaint aggregation and India choropleth figure."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go

from src.geography import normalize_admin_name


PALETTE = {
    "background": "#0B1220",
    "card": "#172337",
    "border": "#29384D",
    "cyan": "#22D3EE",
    "teal": "#2DD4BF",
    "warning": "#FBBF24",
    "critical": "#FB7185",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
}

MAP_MODES = {
    "Complaint distribution": ("complaints", "Complaints"),
    "Open complaints": ("open", "Open complaints"),
    "Reopened complaints": ("reopened", "Reopened complaints"),
    "Recurring patterns": ("patterns", "Recurring patterns"),
}


def district_key(state: object, district: object) -> str:
    state_name = normalize_admin_name(state)
    district_name = normalize_admin_name(district)
    return f"{state_name}|{district_name}" if state_name and district_name else ""


def aggregate_map_metrics(
    mapped_complaints: pd.DataFrame,
    patterns: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate filtered complaints and patterns at state/district level."""
    columns = [
        "district_key", "state", "district", "longitude", "latitude",
        "complaints", "open", "reopened", "patterns",
    ]
    if mapped_complaints.empty:
        return pd.DataFrame(columns=columns)

    metrics = mapped_complaints.groupby(
        ["district_key", "state_geography", "district_geography", "longitude", "latitude"],
        as_index=False,
        dropna=False,
    ).agg(
        complaints=("complaint_id", "nunique"),
        open=("_status", lambda values: int(values.eq("Open").sum())),
        reopened=("_reopened", "sum"),
    ).rename(columns={"state_geography": "state", "district_geography": "district"})

    if not patterns.empty and {"state", "district", "pattern_id"}.issubset(patterns.columns):
        pattern_metrics = patterns.copy()
        pattern_metrics["district_key"] = [district_key(state, district) for state, district in zip(pattern_metrics["state"], pattern_metrics["district"])]
        pattern_metrics = pattern_metrics.groupby("district_key", as_index=False).agg(patterns=("pattern_id", "nunique"))
        metrics = metrics.merge(pattern_metrics, on="district_key", how="left", validate="one_to_one")
    else:
        metrics["patterns"] = 0

    metrics["patterns"] = pd.to_numeric(metrics["patterns"], errors="coerce").fillna(0).astype(int)
    for column in ("complaints", "open", "reopened"):
        metrics[column] = pd.to_numeric(metrics[column], errors="coerce").fillna(0).astype(int)
    return metrics[columns].sort_values(["state", "district"]).reset_index(drop=True)


def _mix_hex(first: str, second: str, fraction: float) -> str:
    left = tuple(int(first[index:index + 2], 16) for index in (1, 3, 5))
    right = tuple(int(second[index:index + 2], 16) for index in (1, 3, 5))
    return "#" + "".join(f"{round(a + (b - a) * fraction):02X}" for a, b in zip(left, right))


def _map_fill_color(value: int, maximum: int) -> str:
    stops = [(0.0, "#26384F"), (0.28, "#24556B"), (0.7, PALETTE["cyan"]), (1.0, PALETTE["teal"])]
    position = min(1.0, max(0.0, value / max(1, maximum)))
    for (start, first), (end, second) in zip(stops, stops[1:]):
        if position <= end:
            return _mix_hex(first, second, (position - start) / (end - start))
    return stops[-1][1]


def _district_shapes(map_geojson: dict, map_values: pd.DataFrame, maximum: int, stride: int = 3) -> list[dict]:
    """Draw district geometry as cartesian SVG paths for consistent rendering."""
    values = map_values.set_index("district_key")["value"].to_dict()
    district_shapes = []
    for feature in map_geojson.get("features", []):
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates", [])
        polygons = [coordinates] if geometry.get("type") == "Polygon" else coordinates
        paths = []
        for polygon in polygons:
            if not polygon:
                continue
            ring = polygon[0]
            if not ring:
                continue
            indexes = list(range(0, len(ring), stride))
            if indexes[-1] != len(ring) - 1:
                indexes.append(len(ring) - 1)
            points = [ring[index] for index in indexes]
            path = "M " + " L ".join(f"{point[0]:.4f},{point[1]:.4f}" for point in points) + " Z"
            paths.append(path)
        if paths:
            key = str(feature.get("properties", {}).get("district_key", ""))
            district_shapes.append(
                {
                    "type": "path",
                    "path": " ".join(paths),
                    "xref": "x",
                    "yref": "y",
                    "layer": "below",
                    "line": {"color": "#63758A", "width": 0.55},
                    "fillcolor": _map_fill_color(int(values.get(key, 0) or 0), maximum),
                }
            )
    return district_shapes


def build_india_map(
    map_geojson: dict,
    metrics: pd.DataFrame,
    mode: str,
    selected_district_key: str | None = None,
) -> tuple[go.Figure, pd.DataFrame]:
    """Build an India district choropleth and one aggregated marker per district."""
    if mode not in MAP_MODES:
        raise ValueError(f"Unknown India map mode: {mode}")
    measure, measure_title = MAP_MODES[mode]
    feature_rows = []
    for feature in map_geojson.get("features", []):
        properties = feature.get("properties", {})
        feature_rows.append(
            {
                "district_key": str(properties.get("district_key", "")),
                "district": str(properties.get("district", "")),
                "state": str(properties.get("state", "")),
            }
        )
    shapes = pd.DataFrame(feature_rows).drop_duplicates("district_key")
    map_values = shapes.merge(metrics, on=["district_key", "district", "state"], how="left", validate="one_to_one")
    for column in ("complaints", "open", "reopened", "patterns"):
        map_values[column] = pd.to_numeric(map_values[column], errors="coerce").fillna(0).astype(int)
    map_values["value"] = map_values[measure]
    max_value = max(1, int(map_values["value"].max()) if not map_values.empty else 1)

    fig = go.Figure()
    district_shapes = _district_shapes(map_geojson, map_values, max_value)

    marker_data = metrics.loc[metrics[measure].gt(0)].copy().reset_index(drop=True)
    marker_data["marker_size"] = marker_data[measure].map(lambda value: min(32, 8 + 4 * math.sqrt(max(0, value))))
    marker_data["is_selected"] = marker_data["district_key"].eq(selected_district_key)
    measure_custom_index = {"complaints": 3, "open": 4, "reopened": 5, "patterns": 6}[measure]
    if not marker_data.empty:
        fig.add_trace(
            go.Scatter(
                x=marker_data["longitude"],
                y=marker_data["latitude"],
                mode="markers",
                name="District aggregate",
                customdata=marker_data[["district_key", "district", "state", "complaints", "open", "reopened", "patterns"]].to_numpy(),
                marker={
                    "size": marker_data["marker_size"],
                    "color": marker_data[measure],
                    "colorscale": [
                        [0.0, "#26384F"],
                        [0.28, "#24556B"],
                        [0.7, PALETTE["cyan"]],
                        [1.0, PALETTE["teal"]],
                    ],
                    "cmin": 0,
                    "cmax": max_value,
                    "showscale": True,
                    "colorbar": {
                        "title": {"text": measure_title, "font": {"color": PALETTE["text"]}},
                        "tickfont": {"color": PALETTE["muted"]},
                        "outlinewidth": 0,
                        "thickness": 12,
                    },
                    "opacity": 0.9,
                    "line": {"color": PALETTE["background"], "width": 1},
                },
                selected={"marker": {"color": PALETTE["teal"], "opacity": 1, "size": 19}},
                selectedpoints=marker_data.index[marker_data["is_selected"]].tolist() or None,
                hovertemplate=(
                    "<b>%{customdata[1]}, %{customdata[2]}</b><br>"
                    f"{measure_title}: %{{customdata[{measure_custom_index}]:,}}<br>"
                    "All filtered complaints: %{customdata[3]:,}<br>"
                    "Open: %{customdata[4]:,} · Reopened: %{customdata[5]:,}<br>"
                    "Approximate district centroid; not an exact complaint address."
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        height=640,
        margin={"l": 0, "r": 0, "t": 8, "b": 0},
        paper_bgcolor=PALETTE["background"],
        plot_bgcolor=PALETTE["background"],
        font={"color": PALETTE["text"], "family": "Inter, sans-serif"},
        clickmode="event+select",
        dragmode="pan",
        xaxis={"range": [66, 101], "visible": False, "showgrid": False, "zeroline": False, "constrain": "domain"},
        yaxis={"range": [5, 38.5], "visible": False, "showgrid": False, "zeroline": False, "scaleanchor": "x", "scaleratio": 1, "constrain": "domain"},
        shapes=district_shapes,
        showlegend=False,
    )
    return fig, marker_data


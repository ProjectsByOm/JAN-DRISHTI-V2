"""Local India administrative boundaries and district-level map matching.

Complaint coordinates are never geocoded or randomized. A complaint is joined
to its district's approximate centroid and remains explicitly district-level.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DISTRICT_BOUNDARIES = DATA_DIR / "india_districts.geojson"
STATE_BOUNDARIES = DATA_DIR / "india_states.geojson"
DISTRICT_LOOKUP = DATA_DIR / "india_district_lookup.csv"
MAP_GEOJSON = DATA_DIR / "india_districts_map.geojson"


def normalize_admin_name(value: object) -> str:
    """Normalize common spelling, punctuation, and administrative suffixes."""
    value = "" if value is None or str(value).casefold() == "nan" else str(value)
    value = unicodedata.normalize("NFKD", value)
    value = "".join(character for character in value if not unicodedata.combining(character))
    value = value.casefold().replace("&", " and ")
    value = re.sub(r"\b(district|dist\.?|zilla)\b", " ", value)
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def _iter_polygons(geometry: dict[str, Any]) -> Iterator[list[Any]]:
    """Yield polygon coordinate rings from a Polygon or MultiPolygon GeoJSON geometry."""
    geometry_type = geometry.get("type")
    coordinates = geometry.get("coordinates", [])
    if geometry_type == "Polygon":
        yield coordinates
    elif geometry_type == "MultiPolygon":
        yield from coordinates


def _ring_centroid(ring: list[list[float]]) -> tuple[float, tuple[float, float]]:
    """Compute signed area and centroid for a closed coordinate ring."""
    twice_area = 0.0
    cx = 0.0
    cy = 0.0
    points = ring if ring and ring[0] == ring[-1] else [*ring, ring[0]] if ring else []
    for start, end in zip(points, points[1:]):
        cross = start[0] * end[1] - end[0] * start[1]
        twice_area += cross
        cx += (start[0] + end[0]) * cross
        cy += (start[1] + end[1]) * cross
    if abs(twice_area) < 1e-12:
        if not points:
            return 0.0, (0.0, 0.0)
        return 0.0, (
            sum(point[0] for point in points[:-1] or points) / len(points[:-1] or points),
            sum(point[1] for point in points[:-1] or points) / len(points[:-1] or points),
        )
    return abs(twice_area) / 2, (cx / (3 * twice_area), cy / (3 * twice_area))


def _polygon_centroid(polygon: list[list[list[float]]]) -> tuple[float, tuple[float, float]]:
    """Compute net area and centroid for a polygon with optional interior holes."""
    if not polygon:
        return 0.0, (0.0, 0.0)
    outer_area, outer_center = _ring_centroid(polygon[0])
    area = outer_area
    weighted_x = outer_center[0] * outer_area
    weighted_y = outer_center[1] * outer_area
    for hole in polygon[1:]:
        hole_area, hole_center = _ring_centroid(hole)
        area -= hole_area
        weighted_x -= hole_center[0] * hole_area
        weighted_y -= hole_center[1] * hole_area
    if area <= 1e-12:
        return outer_area, outer_center
    return area, (weighted_x / area, weighted_y / area)


def _geometry_centroid(geometry: dict[str, Any]) -> tuple[tuple[float, float], list[Any] | None]:
    """Compute area-weighted centroid and return the largest component polygon."""
    total_area = 0.0
    weighted_lon = 0.0
    weighted_lat = 0.0
    largest_polygon = None
    largest_area = -1.0
    for polygon in _iter_polygons(geometry):
        area, (longitude, latitude) = _polygon_centroid(polygon)
        if area > largest_area:
            largest_area = area
            largest_polygon = polygon
        total_area += area
        weighted_lon += longitude * area
        weighted_lat += latitude * area
    if total_area > 0:
        return (weighted_lon / total_area, weighted_lat / total_area), largest_polygon
    return (0.0, 0.0), largest_polygon


def _point_in_ring(point: tuple[float, float], ring: list[list[float]]) -> bool:
    """Return True if a point falls inside or on the boundary of a coordinate ring."""
    x, y = point
    inside = False
    if len(ring) < 3:
        return False
    for first, second in zip(ring, ring[1:] + ring[:1]):
        x1, y1 = first[:2]
        x2, y2 = second[:2]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
    return inside


def _point_in_polygon(point: tuple[float, float], polygon: list[list[list[float]]]) -> bool:
    """Return True if a point is inside the outer ring and outside any holes."""
    if not polygon or not _point_in_ring(point, polygon[0]):
        return False
    return not any(_point_in_ring(point, hole) for hole in polygon[1:])


def _point_in_geometry(point: tuple[float, float], geometry: dict[str, Any]) -> bool:
    """Return True if a point lies inside any polygon of the GeoJSON geometry."""
    return any(_point_in_polygon(point, polygon) for polygon in _iter_polygons(geometry))


def _geometry_bounds(geometry: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Return (min_lon, min_lat, max_lon, max_lat) bounding box for a geometry."""
    longitudes = []
    latitudes = []
    for polygon in _iter_polygons(geometry):
        for ring in polygon:
            for longitude, latitude, *_ in ring:
                longitudes.append(longitude)
                latitudes.append(latitude)
    if not longitudes:
        return None
    return min(longitudes), min(latitudes), max(longitudes), max(latitudes)


def _representative_point(
    geometry: dict[str, Any],
    centroid: tuple[float, float],
    largest_polygon: list[Any] | None,
) -> tuple[float, float]:
    """Return centroid if interior, else a deterministic interior scanline midpoint."""
    if any(_point_in_polygon(centroid, polygon) for polygon in _iter_polygons(geometry)):
        return centroid
    if not largest_polygon:
        return centroid
    ring = largest_polygon[0]
    if len(ring) < 4:
        return centroid
    west = min(point[0] for point in ring)
    east = max(point[0] for point in ring)
    south = min(point[1] for point in ring)
    north = max(point[1] for point in ring)
    for fraction in (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8):
        latitude = south + (north - south) * fraction
        intersections = []
        for first, second in zip(ring, ring[1:]):
            x1, y1 = first[:2]
            x2, y2 = second[:2]
            if (y1 > latitude) != (y2 > latitude):
                intersections.append(x1 + (latitude - y1) * (x2 - x1) / (y2 - y1))
        intersections.sort()
        intervals = list(zip(intersections[0::2], intersections[1::2]))
        for left, right in sorted(intervals, key=lambda pair: pair[1] - pair[0], reverse=True):
            point = ((left + right) / 2, latitude)
            if _point_in_polygon(point, largest_polygon):
                return point
    return ((west + east) / 2, (south + north) / 2)


def _locate_state(point: tuple[float, float], states: list[dict[str, Any]], district_name: str = "") -> str:
    """Resolve the enclosing state name for a representative district coordinate."""
    x, y = point
    candidates = [
        state for state in states
        if state["bounds"][0] - 1e-7 <= x <= state["bounds"][2] + 1e-7
        and state["bounds"][1] - 1e-7 <= y <= state["bounds"][3] + 1e-7
    ]
    matches = [state["name"] for state in candidates if _point_in_geometry(point, state["geometry"])]
    if matches:
        return matches[0]
    # The Lakshadweep district is a dispersed island group whose centroid can
    # fall in a gap between its islands, outside the ADM1 polygon components.
    district_name = normalize_admin_name(district_name)
    same_name_states = [state["name"] for state in states if normalize_admin_name(state["name"]) == district_name]
    return same_name_states[0] if len(same_name_states) == 1 else ""


def _rounded_coordinates(value: Any) -> Any:
    """Recursively round nested GeoJSON coordinate arrays to 4 decimal places."""
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    return [_rounded_coordinates(item) for item in value]


def build_district_catalog(
    district_file: Path = DISTRICT_BOUNDARIES,
    state_file: Path = STATE_BOUNDARIES,
) -> tuple[pd.DataFrame, dict]:
    """Join ADM2 polygons to ADM1 states and calculate reproducible centroids."""
    district_collection = json.loads(Path(district_file).read_text(encoding="utf-8"))
    state_collection = json.loads(Path(state_file).read_text(encoding="utf-8"))
    states = []
    for feature in state_collection.get("features", []):
        geometry = feature.get("geometry") or {}
        bounds = _geometry_bounds(geometry)
        name = str(feature.get("properties", {}).get("shapeName", "")).strip()
        if name and bounds:
            states.append({"name": name, "geometry": geometry, "bounds": bounds})

    rows = []
    map_features = []
    for feature in district_collection.get("features", []):
        properties = feature.get("properties", {})
        geometry = feature.get("geometry") or {}
        district = str(properties.get("shapeName", "")).strip()
        if not district or not geometry:
            continue
        centroid, largest_polygon = _geometry_centroid(geometry)
        location = _representative_point(geometry, centroid, largest_polygon)
        state = _locate_state(location, states, district)
        district_key = f"{normalize_admin_name(state)}|{normalize_admin_name(district)}" if state else ""
        boundary_id = str(properties.get("shapeID", "")).strip()
        rows.append(
            {
                "state": state,
                "district": district,
                "district_key": district_key,
                "boundary_id": boundary_id,
                "longitude": location[0],
                "latitude": location[1],
                "location_precision": "approximate district centroid",
            }
        )
        map_features.append(
            {
                "type": "Feature",
                "id": boundary_id,
                "properties": {
                    "district_key": district_key or f"unmatched|{boundary_id}",
                    "district": district,
                    "state": state,
                },
                "geometry": {
                    "type": geometry["type"],
                    "coordinates": _rounded_coordinates(geometry["coordinates"]),
                },
            }
        )

    catalog = pd.DataFrame(rows)
    return catalog, {"type": "FeatureCollection", "features": map_features}


def save_district_geography() -> pd.DataFrame:
    """Build the local lookup and compact map geometry from bundled source data."""
    if not DISTRICT_BOUNDARIES.exists() or not STATE_BOUNDARIES.exists():
        raise FileNotFoundError(
            "Source ADM1/ADM2 GeoJSON files are not bundled in the compact repository. "
            "See data/INDIA_GEOGRAPHY_SOURCES.md to download them if rebuilding boundaries."
        )
    catalog, map_geojson = build_district_catalog()
    catalog.to_csv(DISTRICT_LOOKUP, index=False, encoding="utf-8-sig")
    MAP_GEOJSON.write_text(
        json.dumps(map_geojson, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return catalog


def load_district_geography() -> tuple[pd.DataFrame, dict]:
    """Load derived local geography; create it once if it is missing."""
    if not DISTRICT_LOOKUP.exists() or not MAP_GEOJSON.exists():
        save_district_geography()
    catalog = pd.read_csv(DISTRICT_LOOKUP).fillna("")
    map_geojson = json.loads(MAP_GEOJSON.read_text(encoding="utf-8"))
    return catalog, map_geojson


def attach_district_geography(complaints: pd.DataFrame, catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve locations by normalized state and district; return mapped and unmatched rows."""
    data = complaints.copy()
    if "state" not in data.columns:
        data["state"] = ""
    data["_district_norm"] = data["district"].map(normalize_admin_name)
    data["_state_norm"] = data["state"].map(normalize_admin_name)
    lookup = catalog.copy()
    lookup["_district_norm"] = lookup["district"].map(normalize_admin_name)
    lookup["_state_norm"] = lookup["state"].map(normalize_admin_name)

    by_pair = lookup.drop_duplicates(["_state_norm", "_district_norm"])
    resolved = data.merge(
        by_pair,
        on=["_state_norm", "_district_norm"],
        how="left",
        suffixes=("", "_geography"),
        validate="many_to_one",
    )
    missing = resolved["district_key"].isna()
    if missing.any():
        by_district = lookup.groupby("_district_norm", as_index=False).agg(
            state_candidates=("state", "nunique"),
            state=("state", "first"),
            district=("district", "first"),
            district_key=("district_key", "first"),
            boundary_id=("boundary_id", "first"),
            longitude=("longitude", "first"),
            latitude=("latitude", "first"),
            location_precision=("location_precision", "first"),
        )
        unambiguous = by_district.loc[by_district["state_candidates"].eq(1)].drop(columns="state_candidates")
        if not unambiguous.empty:
            fallback_by_name = unambiguous.set_index("_district_norm").to_dict(orient="index")
            for row_index in resolved.index[missing]:
                fallback = fallback_by_name.get(resolved.at[row_index, "_district_norm"])
                if fallback:
                    for column in ("state", "district", "district_key", "boundary_id", "longitude", "latitude", "location_precision"):
                        resolved.at[row_index, column] = fallback[column]

    unmatched_mask = resolved["district_key"].isna() | resolved["district_key"].astype(str).eq("")
    unmatched = resolved.loc[unmatched_mask].copy()
    mapped = resolved.loc[~unmatched_mask].copy()
    return mapped.drop(columns=["_district_norm", "_state_norm"], errors="ignore"), unmatched.drop(columns=["_district_norm", "_state_norm"], errors="ignore")

import pandas as pd
import pytest

from src.dashboard_utils import filter_complaints, prepare_complaints
from src.data_generator import generate_dataset
from src.geography import attach_district_geography, load_district_geography
from src.map_view import aggregate_map_metrics, build_india_map


@pytest.fixture(scope="module")
def geography():
    return load_district_geography()


def test_local_geography_has_verified_state_districts_and_centroids(geography):
    catalog, map_geojson = geography
    assert len(catalog) == 735
    assert catalog["state"].nunique() == 36
    assert catalog["state"].ne("").all()
    assert catalog["district_key"].is_unique
    assert catalog["latitude"].between(6, 38).all()
    assert catalog["longitude"].between(67, 99).all()
    assert len(map_geojson["features"]) == 735


def test_location_matching_normalizes_suffix_and_keeps_unknown_unmatched(geography):
    catalog, _ = geography
    complaints = pd.DataFrame(
        {
            "complaint_id": ["C1", "C2"],
            "state": ["Madhya Pradesh", "Madhya Pradesh"],
            "district": ["Bhopal District", "Not a Real District"],
        }
    )
    mapped, unmatched = attach_district_geography(complaints, catalog)
    assert mapped["complaint_id"].tolist() == ["C1"]
    assert mapped.iloc[0]["district_geography"] == "Bhopal"
    assert mapped.iloc[0]["state_geography"] == "Madhya Pradesh"
    assert unmatched["complaint_id"].tolist() == ["C2"]
    assert pd.isna(unmatched.iloc[0]["district_key"]) or unmatched.iloc[0]["district_key"] == ""


def test_map_filters_apply_state_and_state_qualified_district():
    prepared = prepare_complaints(
        pd.DataFrame(
            {
                "complaint_id": ["C1", "C2"],
                "state": ["Madhya Pradesh", "Rajasthan"],
                "district": ["Bhopal", "Bhopal"],
                "department": ["Water", "Water"],
                "category": ["Water", "Water"],
                "status": ["Open", "Open"],
                "registered_at": ["2026-11-01", "2026-11-01"],
            }
        )
    )
    all_options = ["Water"]
    state_only = filter_complaints(prepared, [], all_options, all_options, ["Open"], None, states=["Madhya Pradesh"])
    district_only = filter_complaints(prepared, ["Bhopal · Rajasthan"], all_options, all_options, ["Open"], None)
    assert state_only["complaint_id"].tolist() == ["C1"]
    assert district_only["complaint_id"].tolist() == ["C2"]


def test_generator_uses_synthetic_records_at_real_districts(geography):
    catalog, _ = geography
    data = generate_dataset(1000, catalog=catalog)
    assert len(data) == 1000
    assert data["complaint_id"].is_unique
    assert data["state"].nunique() == 36
    assert data["record_type"].eq("SYNTHETIC DEMONSTRATION").all()
    assert not data["district"].str.contains("Demo District|Sample District|Test District", case=False).any()
    assert not data["district"].str.contains(
        "DATA NOT AVAILABLE|NOT AVAILABLE|UNKNOWN", case=False
    ).any()
    assert set(zip(data["state"], data["district"])).issubset(set(zip(catalog["state"], catalog["district"])))


def test_demo_locations_excludes_placeholder_districts(geography):
    from src.data_generator import _demo_locations
    import random

    catalog, _ = geography
    locations = _demo_locations(catalog, random.Random(42))

    assert locations
    assert all(location["district"] != "DATA NOT AVAILABLE" for location in locations)


def test_map_metrics_and_choropleth_use_district_aggregates():
    mapped = pd.DataFrame(
        {
            "district_key": ["madhya pradesh|bhopal", "madhya pradesh|bhopal"],
            "state_geography": ["Madhya Pradesh", "Madhya Pradesh"],
            "district_geography": ["Bhopal", "Bhopal"],
            "longitude": [77.41, 77.41],
            "latitude": [23.25, 23.25],
            "complaint_id": ["C1", "C2"],
            "_status": ["Open", "Resolved"],
            "_reopened": [True, False],
        }
    )
    patterns = pd.DataFrame(
        {"pattern_id": ["P1"], "state": ["Madhya Pradesh"], "district": ["Bhopal"]}
    )
    metrics = aggregate_map_metrics(mapped, patterns)
    assert metrics.loc[0, "complaints"] == 2
    assert metrics.loc[0, "open"] == 1
    assert metrics.loc[0, "reopened"] == 1
    assert metrics.loc[0, "patterns"] == 1

    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"district_key": "madhya pradesh|bhopal", "district": "Bhopal", "state": "Madhya Pradesh"},
                "geometry": {"type": "Polygon", "coordinates": [[[77, 23], [78, 23], [78, 24], [77, 24], [77, 23]]]},
            }
        ],
    }
    figure, markers = build_india_map(geojson, metrics, "Complaint distribution", "madhya pradesh|bhopal")
    assert [trace.type for trace in figure.data] == ["scatter"]
    assert len(markers) == 1
    assert len(figure.layout.shapes) == 1
    assert figure.layout.shapes[0].type == "path"
    assert figure.data[0].selectedpoints == (0,)

# India map geography data

This directory includes district and state boundary data used by the JAN-DRISHTI map.

## District boundaries and centroid lookup

- Source: [geoBoundaries India ADM2](https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/)
- Boundary source recorded by geoBoundaries: Pathways Data Pvt. Ltd., Local Government Directory (LGD)
- Boundary vintage: 2021; source data last updated 19 January 2023
- Administrative units: 735 district features in the downloaded simplified GeoJSON
- The source includes one `DATA NOT AVAILABLE` placeholder for Ladakh; the demo complaint generator excludes that placeholder and covers the 734 named state/district entries.
- License recorded in source metadata: Open Data Commons Open Database License 1.0 (ODbL 1.0)
- Original simplified file (not bundled in git to keep repository under 10 MB): `india_districts.geojson` (downloadable from geoBoundaries link above)
- Derived files bundled in repo: `india_districts_map.geojson` (simplified for compact rendering), `india_district_lookup.csv`

## State boundaries

- Source: [geoBoundaries India ADM1](https://www.geoboundaries.org/api/current/gbOpen/IND/ADM1/)
- Boundary source recorded by geoBoundaries: DataMeet India community
- Boundary vintage: 2011; source data last updated 11 November 2024
- Administrative units: 36 states and union territories
- License recorded in source metadata: Creative Commons Attribution 2.5 India (CC BY 2.5 IN)
- Original simplified file (not bundled in git to keep repository under 10 MB): `india_states.geojson` (downloadable from geoBoundaries link above)

## Derived point method

District boundaries are joined to state boundaries using a point-in-polygon test. A representative centroid is calculated from the district polygons, with a deterministic interior-point fallback for concave shapes. Coordinates are rounded to four decimal places in the display GeoJSON. Complaint records without an unambiguous state/district match remain unmatched and are not plotted. Map markers aggregate records by district; no coordinate is generated per complaint.

The complaint descriptions, dates, statuses, and distributions in this project are synthetic demonstration data. The location sample is not representative of actual grievance volume, and the 2021 district boundaries may not include later administrative changes. The map is not an official source of current district boundaries.

Please retain attribution to geoBoundaries and the underlying district/state sources when redistributing these boundary or derived files.

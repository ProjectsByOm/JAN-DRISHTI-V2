"""Generate labeled demonstration complaints at real India district locations.

The complaint text, status, dates, and issue group are synthetic. Only the
state/district names and the district centroids come from sourced geography.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from src.geography import load_district_geography


PROJECT_DIR = Path(__file__).resolve().parent.parent
SEED = 42
LOCALITY_LABEL = "District-level aggregate (synthetic)"
DEMO_COMPLAINTS_PER_DISTRICT = 2

ISSUES = [
    {
        "group": "SYNTHETIC_WATER",
        "department": "Water Supply",
        "category": "Water",
        "english": [
            "Residents report interrupted water supply in the district.",
            "Several households report low water pressure in their area.",
            "A recurring water service interruption is reported for review.",
            "Residents request inspection of the local water supply service.",
        ],
        "hindi": [
            "जिले में पानी की आपूर्ति रुकने की समस्या बताई गई है।",
            "कई परिवारों ने अपने क्षेत्र में पानी का दबाव कम बताया है।",
            "पानी की सेवा में बार-बार रुकावट की जांच का अनुरोध है।",
            "स्थानीय जल आपूर्ति सेवा की जांच करने का अनुरोध है।",
        ],
    },
    {
        "group": "SYNTHETIC_ROAD",
        "department": "Public Works",
        "category": "Road",
        "english": [
            "Residents report damaged road sections that need inspection.",
            "A road maintenance request remains pending in the district.",
            "Residents request a review of pothole repairs in their area.",
            "Repeated road surface damage is reported for follow-up.",
        ],
        "hindi": [
            "क्षतिग्रस्त सड़क की जांच के लिए निवेदन दर्ज किया गया है।",
            "जिले में सड़क रखरखाव का अनुरोध लंबित बताया गया है।",
            "गड्ढों की मरम्मत की स्थिति की समीक्षा का अनुरोध है।",
            "सड़क की सतह बार-बार खराब होने की जांच का अनुरोध है।",
        ],
    },
    {
        "group": "SYNTHETIC_ELECTRICITY",
        "department": "Electricity",
        "category": "Electricity",
        "english": [
            "Residents report repeated interruptions to electricity service.",
            "A request to inspect low voltage service has been submitted.",
            "Recurring power interruptions are reported for department review.",
            "Residents request follow-up on an unresolved electricity complaint.",
        ],
        "hindi": [
            "बिजली सेवा में बार-बार रुकावट की शिकायत दर्ज की गई है।",
            "कम वोल्टेज की जांच के लिए अनुरोध किया गया है।",
            "बिजली आपूर्ति में रुकावट की विभागीय जांच का अनुरोध है।",
            "लंबित बिजली शिकायत पर कार्रवाई की जानकारी मांगी गई है।",
        ],
    },
    {
        "group": "SYNTHETIC_DRAINAGE",
        "department": "Municipal Corporation",
        "category": "Drainage",
        "english": [
            "Residents report blocked drainage that needs inspection.",
            "A request for drain cleaning follow-up has been submitted.",
            "Water accumulation near a public drain is reported for review.",
            "Residents request inspection of recurring drainage overflow.",
        ],
        "hindi": [
            "बंद नाली की जांच के लिए निवेदन दर्ज किया गया है।",
            "नाली की सफाई की स्थिति पर कार्रवाई का अनुरोध है।",
            "सार्वजनिक नाली के पास पानी जमा होने की शिकायत है।",
            "नाली से बार-बार पानी बहने की जांच का अनुरोध है।",
        ],
    },
    {
        "group": "SYNTHETIC_STREETLIGHT",
        "department": "Municipal Corporation",
        "category": "Streetlight",
        "english": [
            "Residents report streetlights not working in their area.",
            "A request to inspect public lighting has been submitted.",
            "Several streetlights are reported as needing maintenance.",
            "Residents request follow-up on an unresolved lighting issue.",
        ],
        "hindi": [
            "क्षेत्र में स्ट्रीट लाइट काम नहीं करने की शिकायत है।",
            "सार्वजनिक प्रकाश व्यवस्था की जांच का अनुरोध दर्ज है।",
            "कई स्ट्रीट लाइट के रखरखाव का अनुरोध किया गया है।",
            "लंबित प्रकाश व्यवस्था संबंधी शिकायत पर कार्रवाई चाहिए।",
        ],
    },
]


def _demo_locations(catalog: pd.DataFrame, rng: random.Random) -> list[dict]:
    """Return every valid state/district pair in the local geography catalog."""
    invalid_names = {
        "",
        "data not available",
        "not available",
        "unknown",
        "none",
        "nan",
    }
    state_names = catalog["state"].astype(str).str.strip()
    district_names = catalog["district"].astype(str).str.strip()
    usable = catalog.loc[
        state_names.ne("")
        & ~state_names.str.casefold().isin(invalid_names)
        & ~district_names.str.casefold().isin(invalid_names)
    ].copy()
    # Stable ordering makes every district appear in the generated demo data.
    # Keep the rng argument for compatibility with existing callers.
    del rng
    return (
        usable.sort_values(["state", "district"])
        .drop_duplicates("district_key")
        .to_dict(orient="records")
    )


def generate_dataset(
    total_complaints: int = 1000,
    catalog: pd.DataFrame | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Return reproducible synthetic complaints mapped to verified districts."""
    if total_complaints < 0:
        raise ValueError("total_complaints must be zero or greater")
    if catalog is None:
        catalog, _ = load_district_geography()
    rng = random.Random(seed)
    locations = _demo_locations(catalog, rng)
    if not locations and total_complaints:
        raise ValueError("No district locations could be read from the local geography files")

    today = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0)
    complaints = []
    for index in range(total_complaints):
        location_index = index % len(locations)
        location = locations[location_index]
        # Keep two records in the same service context for each district so
        # the recurring-pattern workflow remains demonstrable at full coverage.
        issue = ISSUES[location_index % len(ISSUES)]
        language = rng.choice(["English", "Hindi"])
        description = rng.choice(issue["english"] if language == "English" else issue["hindi"])
        complaints.append(
            {
                "complaint_id": f"SYN-IND-{index + 1:06d}",
                "description": description,
                "language": language,
                "department": issue["department"],
                "category": issue["category"],
                "state": location["state"],
                "district": location["district"],
                "locality": LOCALITY_LABEL,
                "registered_at": today - timedelta(
                    days=rng.randint(0, 89),
                    hours=rng.randint(0, 23),
                ),
                "status": rng.choices(["Resolved", "Open", "Closed"], weights=[60, 25, 15])[0],
                "reopened": rng.choices([0, 1], weights=[76, 24])[0],
                "issue_group": issue["group"],
                "record_type": "SYNTHETIC DEMONSTRATION",
            }
        )

    dataframe = pd.DataFrame(complaints)
    if not dataframe.empty:
        dataframe = dataframe.sample(frac=1, random_state=seed).reset_index(drop=True)
    return dataframe


def main() -> None:
    """Regenerate all complaint and derived analysis files."""
    catalog, _ = load_district_geography()
    locations = _demo_locations(catalog, random.Random(SEED))
    dataframe = generate_dataset(
        len(locations) * DEMO_COMPLAINTS_PER_DISTRICT,
        catalog=catalog,
    )
    output_directory = PROJECT_DIR / "data"
    output_directory.mkdir(exist_ok=True)
    output_file = output_directory / "complaints.csv"
    dataframe.to_csv(output_file, index=False, encoding="utf-8-sig")

    print("JAN-DRISHTI SYNTHETIC INDIA DEMONSTRATION DATA")
    print(f"Total synthetic complaints: {len(dataframe):,}")
    print(f"States and union territories represented: {dataframe['state'].nunique()}")
    print(
        "State/district pairs represented: "
        f"{len(dataframe[['state', 'district']].drop_duplicates()):,}"
    )
    print(f"Districts in geography catalog: {len(locations)}")
    print(f"Reopened complaints: {int(dataframe['reopened'].sum()):,}")
    print(f"Saved file: {output_file}")
    print("The complaint text/status are synthetic; district names come from the sourced local boundary dataset.")
    print("Sample locations:")
    sample = dataframe[["state", "district", "category", "complaint_id"]].head(10).to_string(index=False)
    print(sample.encode("ascii", "backslashreplace").decode("ascii"))


if __name__ == "__main__":
    main()

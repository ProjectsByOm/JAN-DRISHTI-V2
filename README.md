# JAN-DRISHTI V2

**Chosen Vertical:** **P1 — Grievance Root-Cause Intelligence and Repeat-Complaint Prevention** (Public Service Management Department, CM Helpline 181, and line departments).

JAN-DRISHTI V2 is an AI-assisted grievance intelligence platform built to reduce **repeat complaints**, not merely speed up ticket routing. It moves from isolated complaint tickets to recurring root-cause clusters, resolution-quality signals, service-standard (SLA) flags, emerging hotspot alerts, and a closed-loop officer intervention tracker.

## Approach and Logic

1. **Normalization & Editable Taxonomy (`src/preprocessing.py`, `src/taxonomy.py`):** Standardizes complaint descriptions, timestamps, and open/reopened flags while mapping department/category/language aliases from `data/taxonomy_mapping.csv` (retaining original values in `*_source` columns).
2. **Context-Bounded Clustering (`src/pattern_detector.py`):** Groups records by `(state, department, category, district, locality)`, bridges common Hindi and Hinglish service terms to English, computes combined word (`1–2` n-gram) and character (`1–4` n-gram) TF-IDF cosine similarity, and merges pairs above `0.12` via Union-Find into deterministic `PAT-*` clusters.
3. **Priority & Service Standards (`src/dashboard_utils.py`, `src/service_standards.py`):** Ranks clusters using a transparent weighted attention index (`40%` volume, `30%` reopened rate, `20%` open share, `10%` recency) and compares cluster duration against configurable reference SLAs in `data/service_standards.csv`.
4. **30-Day Emerging Trend Alerts (`src/trend_alerts.py`):** Compares the latest 30-day window against the prior 30-day baseline to flag new groups (`>= 2` recent complaints) or growing groups (`>= 1.5x` increase) along with detection span days.
5. **Responsible Generative AI & Consented Voice Intake (`src/ai_engine.py`):** Screens emails, phone numbers, 8+ digit IDs, URLs, and exact locations before calling Google Gemini (`gemini-3.5-flash-lite`) for individual/pattern root-cause hypotheses, cross-pattern systemic briefings, or consented speech-to-text transcription. Every AI output is logged in a persistent SQLite audit trail (`ai_audit_log`).
6. **Closed-Loop Accountability & Evaluation (`src/intervention_tracker.py`, `src/evaluation.py`):** Officers accept, edit, or reject AI hypotheses, assign owners/due dates, record closure status and follow-up repeat counts, and evaluate clustering F1 by language pair.

## How the Solution Works

- **Automated CSV Pipeline (`src/pipeline.py` or Sidebar Uploader):** Provide a raw complaint CSV (requiring a `description` column) via **Upload & automate CSV** in the dashboard sidebar or `python -m src.pipeline <csv> --launch`. Preprocessing, taxonomy mapping, pattern detection, and dashboard refresh execute end-to-end automatically.
- **Data Bundled:** The active dataset combines **2,500 de-identified public civic complaints** from the BBMP Sahaaya 2.0 open dataset (Karnataka) with **3,500 synthetic records** (100 per state/UT across the remaining 35 states/UTs) so all 36 states/UTs are demonstrable on the India Complaint Map.

## Assumptions Made

- **De-identified Intake:** Citizen PII (names, phone numbers, exact house addresses) is excluded before CSV ingestion; regex screening and SQLite checks act as secondary safeguards, not formal legal anonymization.
- **District-Level Geography:** Complaints are aggregated to approximate ADM2 district centroids (`data/india_district_lookup.csv`, `data/india_districts_map.geojson`); household coordinates are never invented.
- **Decision Support Only:** Patterns are statistical leads, reference SLAs in `data/service_standards.csv` are configurable placeholders, and AI root-cause outputs are explicitly unverified hypotheses requiring officer review—no automated adverse action is taken against complainants or officers.
- **Hybrid Demo Data & Persistence:** Bundled non-Karnataka records and synthetic `issue_group` labels are for demonstration only; real pilots require authorized departmental data and managed encrypted storage in place of local SQLite.

## What the project does

- Detects related complaint text within state, district, department, category, and locality groups using word and character TF-IDF similarity.
- Applies editable department/category/language aliases from `data/taxonomy_mapping.csv`; the original value is retained in a `*_source` column when an alias is applied.
- Uses a small, transparent Hindi-to-English service vocabulary to help match some common Hindi/English terms. This is not full translation or multilingual semantic understanding; it needs human-labeled evaluation before operational use.
- Shows complaint volume, open/reopened signals, district maps, and explainable recent-versus-prior-window trend alerts.
- Offers optional Gemini hypotheses and category-based action drafts. Gemini runs only after a user confirms an individual analysis; it sends screened excerpts to Google.
- Records officer decision, action owner, due date, status, outcome notes, and known follow-up repeat count.
- Computes precision, recall, F1, and accuracy from reviewer-labeled complaint pairs, including scores grouped by language pair.

## Project structure

```text
JAN-DRISHTI-V2/
├── app.py                         Streamlit dashboard entrypoint
├── requirements.txt               Pinned runtime dependencies
├── requirements-dev.txt           Runtime dependencies plus pytest
├── README.md                      Setup, data, demo, and deployment guide
├── .streamlit/config.toml         Local Streamlit configuration
├── src/                           Application, pipeline, UI, and view modules
│   ├── pipeline.py                 One-step CSV -> preprocess -> detect -> launch runner
│   ├── preprocessing.py            Raw complaint normalization
│   ├── pattern_detector.py         Lexical + small Hindi/English term normalization
│   ├── taxonomy.py                 Editable service taxonomy alias mapping
│   ├── trend_alerts.py             Recent-versus-baseline review signals
│   ├── evaluation.py               Labeled-pair metrics and synthetic demo pairs
│   ├── dashboard_utils.py          Filtering, aggregation, and attention index
│   ├── service_standards.py        Configurable category/department reference SLAs
│   ├── geography.py, map_view.py   District matching and map rendering
│   ├── ai_engine.py                Optional Gemini analysis and screening
│   ├── intervention_tracker.py     SQLite officer decision/follow-up records
│   ├── export_utils.py             Safer CSV exports
│   ├── ui/theme.py                 Shared Civic Command theme, KPI cards, and chart helpers
│   └── views/                      Modular dashboard views (analytics, intelligence, evaluation)
├── data/                            Complaint, analysis, and geography files
└── tests/                           Automated offline tests
```

## Run locally

Use Python 3.12. From the project directory:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The checked-in configuration binds to `127.0.0.1`. The hackathon build intentionally has no sign-in; anyone who can reach a hosted URL can use the app. Use only synthetic data in a public demo and follow the event's hosting rules.

## Add complaints and rebuild analysis

1. Back up `data/complaints.csv`.
2. Add one record per row to `data/complaints.csv`. Preserve the headers and save it as UTF-8 CSV. Keep `complaint_id` unique and stable.
3. Use consistent state, district, department, category, and locality names. Do not put names, phone numbers, exact addresses, or unnecessary personal details in the description.
4. Run preprocessing and pattern detection in order:

   ```powershell
   python -m src.preprocessing
   python -m src.pattern_detector
   streamlit run app.py
   ```

`preprocessing.py` applies aliases from `data/taxonomy_mapping.csv` and replaces `data/cleaned_complaints.csv`. When a mapping changes a value, its original value is retained in a `department_source`, `category_source`, or `language_source` column. `pattern_detector.py` replaces `data/recurring_patterns.csv` and `data/complaint_patterns.csv`. The dashboard reads the cleaned complaints, patterns, and pattern-to-complaint links; do not edit those generated files manually.

### Complaint CSV fields

| Column | Guidance |
| --- | --- |
| `complaint_id` | Required in practice; unique stable ID. Missing values are generated, but duplicates are not a valid identifier strategy. |
| `description` | Required text used to find similar issues. Use de-identified factual text. |
| `state` | State or union territory. Used for grouping and map matching. |
| `district` | District matching the selected state. |
| `department` | Responsible department; keep naming consistent. |
| `category` | Service category; keep naming consistent. |
| `locality` | Privacy-appropriate aggregation label. Avoid exact addresses. |
| `registered_at` | Recommended, parseable date/time such as `2026-11-30 14:30:00`. Needed for trend windows. |
| `status` | Recommended. `Open` is counted as open; `Resolved`/`Closed` are treated as resolved. |
| `reopened` | Recommended. Use `1`/`0` or `true`/`false`; used as a resolution-quality signal. |
| `language` | Optional language label, used for language-specific evaluation summaries. |
| `issue_group`, `record_type` | Optional synthetic QA labels. Never treated as real cause labels. |

The detector groups by service and location context before comparing text. The built-in bilingual lexicon only covers a small set of common water, road, electricity, drainage, and lighting terms. It cannot understand arbitrary paraphrases or reliably connect Hindi and English complaints. Add approved language data and evaluate it with reviewers before claiming multilingual accuracy. Add local service aliases to `data/taxonomy_mapping.csv` with columns `field,source_value,canonical_value`; supported fields are `department`, `category`, and `language`.

**Do not run `python -m src.data_generator` after adding complaint records.** It overwrites the active 6,001-record hybrid dataset in `data/complaints.csv` with 1,468 purely synthetic demonstration records covering every named district in the local geography catalog. Run it only to deliberately restore/regenerate the pure synthetic demo data, then run preprocessing and pattern detection again.

## Dashboard walkthrough

1. **Executive overview / Complaint analytics:** inspect counts, open/reopened rates, district and monthly trends.
2. **Emerging trend alerts:** review district/service groups with at least two recent complaints and either no prior-window complaints or a 50% increase over the previous equal 30-day window. Windows are anchored to the newest date in the selected records, making historical demos reproducible. This simple rule is not seasonality-adjusted or statistically significant.
3. **India Complaint Map:** inspect district-level aggregates at approximate district centroids. No individual complaint coordinates are generated.
4. **Recurring patterns / Root-cause intelligence:** inspect linked evidence; optionally request a Gemini hypothesis after confirming authorization to send it.
5. **Preventive action center / Intervention tracker:** review category-based or AI-assisted action drafts; record who will act, when, implementation status, and what happened at follow-up.
6. **Evaluation lab:** click **Evaluate bundled synthetic demo labels** to demonstrate metrics based on the generator's synthetic `issue_group` values, or upload reviewer-labeled pairs for a meaningful evaluation.

### Labeled-pair evaluation format

Upload a CSV with these headers:

```csv
complaint_id_a,complaint_id_b,is_related,language
ID-001,ID-002,true,Hindi–Hindi
ID-003,ID-004,false,English–English
```

`is_related` accepts `true`/`false`, `1`/`0`, or `related`/`unrelated`. A pair is predicted related if both complaint IDs share a detected pattern. Include both related and unrelated examples; sample representative departments, districts, and language pairs. Keep a held-out set for final reporting. The uploaded file is evaluated in memory and is not stored by the app.

## Gemini configuration

Gemini is optional. Copy `.env.example` to the ignored `.env` file and put the key there:

```dotenv
GEMINI_API_KEY=your-key
```

Individual dashboard analyses require a separate confirmation. Basic screening catches common emails, phone numbers, long numeric IDs, and URLs, but can miss names, addresses, and other sensitive details; it is not anonymization. Do not send real complaint data to Google without data-owner authorization, privacy review, and approval for the external processor. API use may incur charges.

Batch analysis of every pattern is separately blocked unless explicitly enabled. Use only after review:

```powershell
$env:JAN_DRISHTI_ALLOW_BATCH_AI = "true"
python -m src.pattern_analysis
Remove-Item Env:\JAN_DRISHTI_ALLOW_BATCH_AI
```

This writes `data/analyzed_patterns.csv` and sends representative complaint excerpts for every pattern.

## Deploy for a hackathon

Deploy this repository using the Python/Streamlit hosting method supported by your hackathon. Configure the service to install `requirements.txt` and launch:

```text
streamlit run app.py
```

If the host requires a port, use the port supplied by the platform. The app has no sign-in by design, so anyone who can reach the deployed URL can use it. Use only synthetic data in a public demo and follow the event's hosting rules. Do not use this unauthenticated build for real grievances.

Set `GEMINI_API_KEY` in the hosting platform's secret/environment settings only if you plan to demo Gemini analysis. Do not commit `.env` or place API keys in source code. The intervention database is local SQLite; hosted filesystems may be temporary, so feedback can disappear when an instance restarts. Treat the tracker as demo-only unless the platform provides approved persistent storage.

## Feedback storage and data limits

Officer follow-up is stored in local SQLite. SQLite here is not encrypted at rest and is only a single-instance demo store. Do not use it as an approved multi-user or production database. GeoJSON source vintages and attribution are documented in `data/INDIA_GEOGRAPHY_SOURCES.md`.

The prototype does not connect to CM Helpline, speech-to-text, departmental systems, or live service-standard rules. Those require approved interfaces, consent/data-sharing agreements, and governance. No automated action is taken against a complainant or officer; outputs are for human review.

## Tests

Install development dependencies and run the offline suite:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests mock Gemini and do not require an API key or make external requests.

## Before a real pilot

- Obtain authorized, de-identified historical data and a human-reviewed evaluation set.
- Measure precision, recall, F1, and false-positive rates by language, department, and district before selecting thresholds.
- Confirm ownership, purpose limits, retention/deletion, audit logging, and access policies with the department.
- Add approved authentication/access controls, encrypted managed persistence, backups, and deployment monitoring.
- Run in shadow mode with one department and selected districts; officers must verify evidence and cause hypotheses.
- Track action closure and repeat complaints over an agreed follow-up period; do not infer causality from a simple before/after count.

# ⚡ Power Outage Risk Pipeline

> **Which US electric utilities are most likely to fail — and can storm exposure predict it?**
> End-to-end data engineering + ML pipeline on 3.4M records across 1,677 utilities and 50 states.

[![CI](https://github.com/SejalKhade/Power-Outage-Risk-Pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/SejalKhade/Power-Outage-Risk-Pipeline/actions/workflows/ci.yml)
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-HuggingFace-orange)](https://sejjjallll-power-outage-risk-dashboard.hf.space)
[![AWS S3](https://img.shields.io/badge/AWS-S3%20%2B%20Athena-yellow?logo=amazon-aws)](docs/aws_run.md)
[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](requirements.txt)

**🔗 [Live Dashboard →](https://sejjjallll-power-outage-risk-dashboard.hf.space)** · **[AWS Run Evidence →](docs/aws_run.md)**

---

## What it does

1. **Ingests** 3.44M rows from EIA-861 (utility reliability) + NOAA Storm Events 2024
2. **Cleans** through a Bronze → Silver → Gold medallion pipeline with quarantine, deduplication and a data-quality gate
3. **Engineers** 46 features per utility — storm exposure, outage duration, economic impact, grid structure
4. **Trains** 28 ML experiments (7 classifiers × 2 feature sets × 2 thresholds) tracked in MLflow
5. **Serves** predictions via FastAPI and an interactive Gradio dashboard on Hugging Face Spaces
6. **Publishes** all pipeline layers to Amazon S3, queryable in Athena — row counts verified end-to-end

---

## Key Results

| Metric | Value |
|---|---|
| Raw records processed | **3,441,325** → 2,504,145 after dedup → **1,677 utilities** |
| Features engineered | **46** (storm, outage, economic, grid) |
| High Risk utilities identified | **336 of 1,677 (20%)** across all 50 states |
| ML experiments tracked | **28** (MLflow) |
| Weather feature uplift | **+54% ROC-AUC** (0.50 utility-only → 0.77 with storm features) |
| Final model ROC-AUC | **0.667** (leakage-corrected from 1.0) |
| Estimated annual economic loss | **$74.5B** |
| AWS Athena row-count check | **PASS** — manifest matches Athena exactly ([evidence](docs/aws_run.md)) |
| Use case | Utility risk scores support PPA counterparty evaluation — a utility with elevated SAIDI/SAIFI risk introduces delivery uncertainty for long-term energy contracts |

---

## Screenshots

**Live Dashboard — Gradio + Folium on Hugging Face Spaces**
![Dashboard](docs/images/dashboard.png)

**FastAPI Swagger UI**
![FastAPI Swagger](docs/images/api-swagger.png)

**MLflow — 28 Tracked Experiments**
![MLflow](docs/images/mlflow.png)

---

## Architecture

```
Raw Data (1.5 GB CSV)
    │
    ▼
┌──────────────────────────────────────────────────────────────────┐
│  Medallion Pipeline                                               │
│                                                                  │
│  Bronze ──► Silver ──► Quality Gate ──► Gold                     │
│  (raw)     (typed,      (fail if >1%    (1 row/utility)          │
│            deduped,      quarantined)                            │
│            quarantine)                                           │
│                                                                  │
│  Engines: DuckDB (single machine) · PySpark (EMR/Databricks)    │
│  Orchestration: Prefect · Apache Airflow (8-task DAG)           │
│  Transformations: dbt models (Silver + Gold)                    │
└──────────────────────────┬───────────────────────────────────────┘
                           │
          ┌────────────────┼──────────────┬──────────────┐
          ▼                ▼              ▼              ▼
     Amazon S3          FastAPI        Gradio          SHAP
     + Athena           /predict       Dashboard       Explainability
     (Parquet,          /health        (HF Spaces)     (per-utility
      partitioned,       /docs                          risk drivers)
      verified)
```

---

## Highlighted Technical Decisions

### Data Leakage Detection
Initial models returned ROC-AUC = 1.0 — a clear signal of leakage.

**Root cause:** Features `estimated_annual_loss_usd`, `nerc_sla_breach_risk`, and `sla_breach_margin_min` were derived directly from SAIDI, which also defines the target label. The model was predicting risk *from* risk.

**Fix:** Removed all SAIDI-derived features, retrained all 28 experiments. ROC-AUC corrected: **1.0 → 0.667**.

### Medallion Pipeline (DuckDB, not Spark)
3.4M rows / 1.5 GB runs in ~90 seconds on a single machine. Each run:
- Appends a new Bronze batch (never overwrites)
- Quarantines invalid rows with a reason code
- Enforces `bronze_rows == quarantined + duplicates + silver_rows`
- Writes a JSON manifest (source hash, row counts, coercions)

### Prefect Orchestration + Quality Gate
- Each layer is its own Prefect task with retries (S3 uploads back off 10s → 30s → 60s)
- Quality gate **fails the run before Gold is built** if >1% of rows are quarantined
- Supports cron scheduling: `--serve "0 6 * * *"`

### AWS S3 + Athena
- Layers published as partitioned Parquet (`batch_id=<id>/`) with AES256 encryption
- Silver/Gold columns sanitized to snake_case for Athena compatibility
- Each upload size-verified post-transfer
- Row counts verified in Athena against the local manifest — **[PASS](docs/aws_run.md)**

### Azure Data Lake Storage Gen2 + Azure Data Factory
`src/adls_publish.py` mirrors the S3 publisher for Azure environments:
- Uploads Bronze / Silver / Gold / manifest to ADLS Gen2 at the same Hive-partitioned layout (`batch_id=<id>/`)
- Columns sanitized to snake_case with Synapse Analytics–compatible types
- Each blob size-verified post-transfer; generates `CREATE EXTERNAL TABLE` DDL for Synapse serverless SQL pool
- Credentials resolved via `DefaultAzureCredential` (service principal → Managed Identity → `az login`) — no hardcoded keys

`azure/adf/pipeline.json` is an ARM-deployable Azure Data Factory pipeline with 8 activities mirroring the Airflow DAG:

```
ValidateSource → LandBronze → BuildSilver → QualityGate → BuildGold → RunDbtTransforms → PublishToADLS → NotifyCompletion
```

- Bronze ingested via ADF Copy activity; Silver and Gold computed in Azure Databricks notebooks
- Quality gate fails the pipeline before Gold is built if > 1% quarantined
- dbt triggered via dbt Cloud REST API
- Completion webhook posts to Azure Monitor / Logic Apps

### Azure Databricks — Delta Lake Notebooks + Asset Bundle Job

`databricks/` contains two importable notebooks and a Databricks Asset Bundle job config:

| File | Purpose |
|---|---|
| `notebooks/01_bronze_silver.py` | Land raw CSV as Bronze Delta (append, partitioned by `_batch_id`), validate + deduplicate to Silver Delta, enforce quality gate (>1% quarantine fails run) |
| `notebooks/02_gold_delta.py` | Aggregate Silver → Gold utility risk scores, write Gold Delta tables, validate row count against DuckDB baseline (1,677 utilities), write manifest to ADLS |
| `databricks.yml` | Databricks Asset Bundle — 2-task job, job cluster (Databricks Runtime 15.4 LTS), daily schedule 06:00 UTC, auto-retry with 30s backoff |

Both notebooks use `dbutils.jobs.taskValues` to pass `batch_id`, `base_path`, and row counts between tasks — same pattern as the Airflow DAG's XCom.

```bash
# Deploy and run via Databricks CLI (v0.200+)
databricks bundle deploy --target dev
databricks bundle run power_outage_risk_job --target dev

# Local Delta Lake testing (without a Databricks workspace)
python -m src.medallion_spark --raw data/raw/merged_utility_storm_2024.csv --delta
```

`src/medallion_spark.py` now supports `--delta` flag: same Bronze→Silver logic, writes Delta format with ACID transactions and time-travel instead of plain Parquet.

### Microsoft Fabric — Lakehouse Shortcut → Warehouse → Power BI

`azure/fabric/README_fabric.md` documents the final analytics layer:

- **Lakehouse shortcut** points directly at the ADLS Gen2 Delta Lake Gold tables — no data copy, no duplicate storage
- **DirectLake mode** — Power BI reads Parquet files directly from ADLS; no Import-mode refresh needed
- **Fabric Warehouse SQL views** enforce a clean schema boundary between raw Delta files and BI consumers
- **Power BI semantic model** — 6 DAX measures, 10 recommended visuals (map, bar, donut, scatter, slicers)

Full Azure stack:
```
Raw CSV → ADF → ADLS Gen2 (Parquet) → Databricks (Delta Lake) → Fabric Lakehouse → Fabric Warehouse → Power BI
```

See [`azure/fabric/README_fabric.md`](azure/fabric/README_fabric.md) for step-by-step setup, SQL view definitions, and DAX measures.

```bash
# Publish to Azure Data Lake Storage Gen2
export ADLS_ACCOUNT_NAME=myadlsaccount
export ADLS_CONTAINER=power-outage
python -m src.adls_publish --data-dir data --batch-id <id>

# With Synapse DDL output
python -m src.adls_publish --data-dir data --batch-id <id> --synapse-ddl
```

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data pipeline | Python · DuckDB · Pandas · NumPy |
| Distributed ETL | PySpark (Bronze → Silver on EMR / Databricks) |
| Orchestration | Prefect · Apache Airflow (8-task DAG, exponential backoff) |
| Transformations | dbt (DuckDB adapter) — Silver + Gold models |
| ML | Scikit-learn · XGBoost · LightGBM · MLflow (28 experiments) |
| Explainability | SHAP — per-utility top drivers, beeswarm + summary plots |
| Cloud (AWS) | AWS S3 · AWS Athena · boto3 |
| Cloud (Azure) | ADLS Gen2 · Azure Databricks (Delta Lake) · Azure Data Factory · Microsoft Fabric · Power BI |
| API | FastAPI · Pydantic · Uvicorn |
| Dashboard | Gradio · Folium · Plotly |
| DevOps | Docker · GitHub Actions CI · Hugging Face Spaces |

---

## Run Locally

```bash
git clone https://github.com/SejalKhade/Power-Outage-Risk-Pipeline.git
cd Power-Outage-Risk-Pipeline
pip install -r requirements.txt

# Medallion pipeline (Bronze → Silver → Gold)
python -m src.medallion --raw data/raw/merged_utility_storm_2024.csv --sync-legacy

# Orchestrated pipeline with Prefect
python -m src.flows --raw data/raw/merged_utility_storm_2024.csv

# Publish to S3
python -m src.flows --raw data/raw/merged_utility_storm_2024.csv --s3-bucket my-bucket

# Publish to Azure Data Lake Storage Gen2
export ADLS_ACCOUNT_NAME=myadlsaccount   # or set ADLS_ACCOUNT_KEY / AZURE_STORAGE_CONNECTION_STRING
export ADLS_CONTAINER=power-outage
python -m src.adls_publish --data-dir data --batch-id <id> --synapse-ddl

# PySpark Bronze → Silver (cluster / EMR scale)
python -m src.medallion_spark --raw data/raw/merged_utility_storm_2024.csv
# or: spark-submit src/medallion_spark.py --raw data/raw/merged_utility_storm_2024.csv

# Train ML models (28 experiments, MLflow tracked)
python -m src.train

# SHAP explainability (generates outputs/shap/)
python -m src.explain

# dbt transformations (Silver + Gold models)
cd dbt_project && dbt run --profiles-dir . --target dev
cd dbt_project && dbt test --profiles-dir . --target dev

# Apache Airflow (requires: pip install apache-airflow)
airflow standalone                                      # start UI at localhost:8080
airflow dags trigger power_outage_risk_pipeline         # manual trigger

# REST API
uvicorn api.main:app --reload        # → http://localhost:8000/docs

# Dashboard
python dashboard/app_gradio.py       # → http://localhost:7860

# Docker
docker build -t power-outage-risk .
docker run -p 8000:8000 power-outage-risk
```

---

## Testing & CI

```bash
# Run the full test suite (21 tests)
pytest tests/ -v

# Run with coverage
pytest tests/ -v --tb=short
```

**What the tests cover:**

| Test file | What it verifies |
|---|---|
| `tests/test_utils.py` | `safe_num` parsing, damage string conversion (`$1.5M` → 1,500,000, `$2B` → 2,000,000,000, empty → 0) |
| `tests/test_medallion.py` | Bronze → Silver → Gold row-count identity (`bronze == silver + quarantined + duplicates`), quarantine logic, schema coercion, manifest JSON |
| `tests/test_flows_s3.py` | Prefect flow end-to-end with mocked S3 (moto) — no AWS account needed; verifies S3 object count and manifest |

**GitHub Actions CI** runs on every push and pull request to `main`:
1. Install dependencies
2. Verify all pipeline files exist
3. Confirm API + src imports are clean
4. `pytest tests/ -v`

The S3 tests use **moto** (AWS mock library) — the full upload/verify flow runs in CI without real AWS credentials.

---

## Repository Structure

```
Power-Outage-Risk-Pipeline/
├── src/
│   ├── medallion.py        Bronze → Silver → Gold (DuckDB SQL)
│   ├── medallion_spark.py  Bronze → Silver in PySpark (EMR / Databricks)
│   ├── flows.py            Prefect orchestration: quality gate, retries, S3
│   ├── s3_publish.py       S3 upload + Athena DDL generation
│   ├── features.py         Feature engineering (46 features)
│   ├── train.py            28 MLflow experiments
│   ├── explain.py          SHAP explainability: summary, beeswarm, per-utility JSON
│   ├── preprocess.py       Original pandas pipeline stage
│   └── utils.py            Shared helpers
├── airflow/
│   └── dags/
│       └── power_outage_pipeline.py  8-task Airflow DAG (daily, exponential backoff)
├── dbt_project/
│   ├── models/silver/stg_outage_events.sql
│   ├── models/gold/utility_risk_summary.sql
│   ├── models/gold/state_risk_summary.sql
│   ├── dbt_project.yml
│   └── profiles.yml
├── databricks/
│   ├── notebooks/
│   │   ├── 01_bronze_silver.py  Bronze Delta (append) + Silver Delta + quality gate
│   │   └── 02_gold_delta.py     Gold Delta + row-count validation vs DuckDB baseline + manifest
│   └── databricks.yml           Asset Bundle job: 2 tasks, DBR 15.4 LTS, daily 06:00 UTC
├── azure/
│   ├── adf/
│   │   └── pipeline.json        ARM-deployable ADF pipeline (8 activities, mirrors Airflow DAG)
│   └── fabric/
│       └── README_fabric.md     Fabric Lakehouse shortcut → Warehouse views → Power BI semantic model
├── queries/                6 SQL queries (DuckDB) — high risk, state summary, NERC, economic
├── api/
│   └── main.py             FastAPI /predict /health /docs
├── dashboard/
│   └── app_gradio.py       Gradio dashboard (Hugging Face Spaces)
├── scripts/
│   ├── aws_check.py        End-to-end S3 + Athena verification
│   └── upload_to_s3.py     Standalone S3 upload for existing outputs
├── outputs/
│   ├── models/best_model.pkl
│   └── shap/               shap_summary.png, shap_beeswarm.png, shap_report.csv, top_drivers.json
├── tests/                  21 tests: utils, medallion, flows, S3
├── docs/
│   ├── aws_run.md          AWS run evidence (Athena PASS)
│   ├── business_requirements.md  Full BRD — stakeholders, FR-01 to FR-21, acceptance criteria
│   └── images/             Screenshots
├── .github/workflows/ci.yml  GitHub Actions CI
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Explainability — SHAP Feature Importance

`src/explain.py` explains *why* the model classifies a utility as High Risk using SHAP values.

```bash
python -m src.explain
# Outputs: outputs/shap/shap_summary.png, shap_beeswarm.png, shap_report.csv, top_drivers.json
```

**Top global risk drivers (from the trained model):**

| Feature | Mean |SHAP| | Direction |
|---|---|---|
| Direct Deaths | 0.308 | Higher → more risk |
| Log Storm Damage | 0.227 | Higher → more risk |
| Storm Magnitude | 0.179 | Higher → more risk |
| Storm Event Count | 0.166 | Higher → more risk |

The `outputs/shap/top_drivers.json` file contains per-utility explanations — each utility's top 5 risk drivers with direction and magnitude. This answers the DA/BA question: *"Why is this utility flagged?"*

---

## Distributed Processing — PySpark

`src/medallion_spark.py` reimplements the Bronze → Silver stage in PySpark for cluster/cloud environments (AWS EMR, Databricks). Same cleaning rules as the DuckDB pipeline.

```bash
python -m src.medallion_spark --raw data/raw/merged_utility_storm_2024.csv
# or: spark-submit src/medallion_spark.py --raw ...
```

| Engine | Use when | Runtime (3.4M rows) |
|---|---|---|
| DuckDB (`medallion.py`) | Single machine, < 50 GB | ~90 seconds |
| PySpark (`medallion_spark.py`) | Cluster / EMR / Databricks, > 50 GB | Scales horizontally |

---

## Orchestration — Airflow DAG

`airflow/dags/power_outage_pipeline.py` provides an Apache Airflow DAG that mirrors the Prefect flow — for teams whose infrastructure runs Airflow.

```
validate_source → land_bronze → build_silver → quality_gate → build_gold → run_dbt → publish_s3 → notify
```

- Schedule: daily at 06:00 UTC
- Retries: 2 per task with exponential backoff
- Quality gate fails the DAG before Gold is built if > 1% quarantined
- S3 publish task retries 3 times (10s → 30s → 60s backoff)

---

## Transformations — dbt

`dbt_project/` contains dbt models (DuckDB adapter) for the Silver and Gold layers:

| Model | Layer | Description |
|---|---|---|
| `stg_outage_events` | Silver | Validated, typed, deduplicated events for 50 US states |
| `utility_risk_summary` | Gold | One row per utility — risk scores, economic impact, storm exposure |
| `state_risk_summary` | Gold | State-level aggregation for regulatory reporting |

```bash
cd dbt_project
dbt run --profiles-dir . --target dev
dbt test --profiles-dir . --target dev
```

---

## SQL Analysis Queries

Six business-focused queries in [`queries/`](queries/) covering the core analytical questions:

| Query | Business Question |
|---|---|
| [01_high_risk_utilities.sql](queries/01_high_risk_utilities.sql) | Which utilities are highest risk and what is their economic impact? |
| [02_state_risk_summary.sql](queries/02_state_risk_summary.sql) | Which states have the worst outage reliability? |
| [03_storm_impact_analysis.sql](queries/03_storm_impact_analysis.sql) | Does storm exposure predict outage risk? |
| [04_nerc_regional_benchmark.sql](queries/04_nerc_regional_benchmark.sql) | How does each NERC region compare vs the national average? |
| [05_ownership_risk_profile.sql](queries/05_ownership_risk_profile.sql) | Which ownership types carry the most reliability risk? |
| [06_economic_impact_top_utilities.sql](queries/06_economic_impact_top_utilities.sql) | Which utilities drive the most economic loss? |

Run any query with DuckDB: `duckdb -c ".read queries/01_high_risk_utilities.sql"`

---

## Business Requirements Document

Full BRD available at [`docs/business_requirements.md`](docs/business_requirements.md) — covers stakeholders, functional requirements, acceptance criteria, and future roadmap.

---

## Data Sources

| Source | Description |
|---|---|
| [EIA-861](https://www.eia.gov/electricity/data/eia861/) | Annual Electric Power Industry Report — reliability (SAIDI/SAIFI), service territory, utility data |
| [NOAA Storm Events 2024](https://www.ncdc.noaa.gov/stormevents/) | Severe weather events with damage, injuries, deaths |

Raw data: 1.5 GB CSV (`merged_utility_storm_2024.csv`) — not stored in the repo.

---

## Author

**Sejal Khade** — MS Data Science · University of Texas at Arlington · May 2026

[GitHub](https://github.com/SejalKhade) · [LinkedIn](https://linkedin.com/in/sejallk) · [Live Dashboard](https://sejjjallll-power-outage-risk-dashboard.hf.space)

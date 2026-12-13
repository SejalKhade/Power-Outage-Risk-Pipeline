# Microsoft Fabric Integration — Power Outage Risk Pipeline

This document describes how the Gold layer produced by this pipeline connects to
Microsoft Fabric for SQL analytics and Power BI reporting — completing the full
Azure data stack:

```
Raw CSV
  → Azure Data Factory (orchestration)       azure/adf/pipeline.json
  → ADLS Gen2 (Bronze / Silver / Gold)       src/adls_publish.py
  → Azure Databricks (PySpark + Delta Lake)  src/medallion_spark.py
  → Microsoft Fabric Lakehouse (shortcut)    ← this document
  → Fabric Warehouse (SQL views)
  → Power BI semantic model (risk reporting)
```

---

## 1. Prerequisites

| Resource | Notes |
|---|---|
| Microsoft Fabric workspace | F2 capacity or above (or Trial capacity) |
| ADLS Gen2 account | The same account used by `src/adls_publish.py` |
| Gold layer in Delta format | See §2 below — requires one extra write step in Databricks |

---

## 2. Write Gold as Delta Lake (Databricks notebook addition)

The DuckDB pipeline writes Gold as plain Parquet. For Fabric Lakehouse shortcuts,
Delta Lake format is preferred because Fabric reads the Delta transaction log for
schema evolution and time-travel. Add this to the Databricks `medallion_gold` notebook
after the existing Gold write:

```python
# In Azure Databricks — append to medallion_gold notebook
gold_path = f"abfss://{container}@{account}.dfs.core.windows.net/{prefix}/gold"

# Read the Parquet Gold that ADF / adls_publish already wrote
gold_df = spark.read.parquet(f"{gold_path}/utility_features/batch_id={batch_id}/")

# Overwrite as Delta (merge-schema so new columns don't break existing readers)
(gold_df
 .write
 .format("delta")
 .mode("overwrite")
 .option("mergeSchema", "true")
 .option("delta.columnMapping.mode", "name")   # allows spaces / special chars
 .save(f"{gold_path}_delta/utility_features/"))

# State risk summary
state_df = spark.read.parquet(f"{gold_path}/state_risk_summary/batch_id={batch_id}/")
(state_df
 .write
 .format("delta")
 .mode("overwrite")
 .option("mergeSchema", "true")
 .save(f"{gold_path}_delta/state_risk_summary/"))

print("Gold Delta Lake write complete")
```

After this runs, the Delta tables live at:
```
abfss://power-outage@<account>.dfs.core.windows.net/power-outage/gold_delta/utility_features/
abfss://power-outage@<account>.dfs.core.windows.net/power-outage/gold_delta/state_risk_summary/
```

---

## 3. Connect to Microsoft Fabric Lakehouse via Shortcut

A **Fabric Lakehouse shortcut** points directly at the ADLS Gen2 Delta tables without
copying data — no ETL, no duplicate storage cost.

### Steps (Fabric Portal)

1. Open your Fabric workspace → **New** → **Lakehouse** → name it `PowerOutageRisk`
2. In the Lakehouse, open **Tables** → **New shortcut**
3. Select **Azure Data Lake Storage Gen2**
4. Fill in:

   | Field | Value |
   |---|---|
   | URL | `https://<account>.dfs.core.windows.net` |
   | Authentication | Account key **or** Service Principal (recommended for prod) |
   | Path | `power-outage/power-outage/gold_delta/utility_features` |
   | Shortcut name | `utility_features` |

5. Repeat for `state_risk_summary`

Fabric reads the Delta transaction log automatically — the shortcut stays in sync
with every new Databricks write. No scheduled refresh needed.

---

## 4. Fabric Warehouse — SQL Views for Analytics

Create a **Fabric Warehouse** (not Lakehouse SQL endpoint) for governed SQL access.
In Fabric Studio → Develop → New SQL query, run:

```sql
-- Connect the Warehouse to the Lakehouse shortcut
CREATE VIEW [dbo].[utility_risk_summary] AS
SELECT
    utility_number,
    utility_name,
    state,
    ownership,
    nerc_region,
    county_count,
    saidi_min_per_yr,
    saifi_times_per_yr,
    caidi_min_per_interruption,
    saidi_vs_national_avg,
    saidi_national_comparison,
    weather_event_count,
    storm_damage_m_usd,
    injuries_direct,
    deaths_direct,
    human_impact_score,
    risk_score,
    risk_category,
    high_risk,
    nerc_sla_breach_risk,
    est_annual_loss_m_usd,
    investment_priority_score,
    risk_rank_in_state,
    saidi_category
FROM [PowerOutageRisk].[dbo].[utility_features];   -- references the Lakehouse shortcut


CREATE VIEW [dbo].[state_risk_summary] AS
SELECT
    state,
    total_utilities,
    high_risk_count,
    high_risk_pct,
    avg_saidi_min_per_yr,
    avg_saifi_times_per_yr,
    total_storm_events,
    total_storm_damage_m_usd,
    total_est_loss_m_usd,
    nerc_breach_count,
    total_injuries,
    total_deaths,
    saidi_rank_worst_first
FROM [PowerOutageRisk].[dbo].[state_risk_summary];


-- High-risk utilities for executive dashboard
CREATE VIEW [dbo].[high_risk_utilities] AS
SELECT
    utility_name,
    state,
    ownership,
    nerc_region,
    risk_score,
    risk_category,
    saidi_min_per_yr,
    est_annual_loss_m_usd,
    investment_priority_score,
    risk_rank_in_state
FROM [dbo].[utility_risk_summary]
WHERE risk_category = 'High Risk'
ORDER BY risk_score DESC;


-- NERC regional benchmark
CREATE VIEW [dbo].[nerc_regional_benchmark] AS
SELECT
    nerc_region,
    COUNT(*)                                            AS utility_count,
    ROUND(AVG(saidi_min_per_yr), 1)                    AS avg_saidi,
    ROUND(AVG(risk_score), 4)                          AS avg_risk_score,
    SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
    ROUND(100.0 * SUM(CASE WHEN risk_category = 'High Risk' THEN 1 ELSE 0 END) / COUNT(*), 1) AS high_risk_pct,
    ROUND(SUM(est_annual_loss_m_usd), 1)               AS total_est_loss_m_usd
FROM [dbo].[utility_risk_summary]
GROUP BY nerc_region
ORDER BY avg_risk_score DESC;
```

---

## 5. Power BI Semantic Model

Connect Power BI Desktop (or Fabric Power BI) to the Fabric Warehouse:

**Data source:** Fabric Warehouse → `PowerOutageRisk`
**Tables to import:** `utility_risk_summary`, `state_risk_summary`, `high_risk_utilities`, `nerc_regional_benchmark`

### Relationships
```
utility_risk_summary[state] → state_risk_summary[state]  (many-to-one)
```

### DAX Measures

```dax
-- KPI: total utilities analysed
Total Utilities = COUNTROWS(utility_risk_summary)

-- KPI: high-risk count
High Risk Count = CALCULATE(COUNTROWS(utility_risk_summary), utility_risk_summary[risk_category] = "High Risk")

-- KPI: high-risk percentage
High Risk % = DIVIDE([High Risk Count], [Total Utilities], 0)

-- KPI: estimated annual economic loss
Total Est Loss ($B) = DIVIDE(SUM(utility_risk_summary[est_annual_loss_m_usd]), 1000, 0)

-- Average SAIDI for selected utilities
Avg SAIDI = AVERAGE(utility_risk_summary[saidi_min_per_yr])

-- NERC SLA breach count
NERC Breach Count = SUM(utility_risk_summary[nerc_sla_breach_risk])

-- Investment priority (top N selection)
Top N Investment Priority =
CALCULATE(
    SUM(utility_risk_summary[investment_priority_score]),
    TOPN(10, utility_risk_summary, utility_risk_summary[investment_priority_score], DESC)
)
```

### Recommended Visuals

| Visual | Fields | Purpose |
|---|---|---|
| KPI card | High Risk Count | Headline metric |
| KPI card | High Risk % | Percentage at risk |
| KPI card | Total Est Loss ($B) | Economic impact |
| KPI card | Avg SAIDI | Reliability baseline |
| Filled map | state, High Risk % | Geographic risk distribution |
| Bar chart | utility_name, risk_score | Top 20 highest-risk utilities |
| Donut chart | ownership, High Risk Count | Risk by ownership type |
| Bar chart | nerc_region, avg_risk_score | NERC regional benchmark |
| Scatter | saidi_min_per_yr, storm_damage_m_usd, risk_score (size) | Storm exposure vs SAIDI |
| Slicer | state | Filter by state |
| Slicer | nerc_region | Filter by NERC region |
| Slicer | ownership | Filter by ownership type |

### Publish

1. **File → Publish → Publish to Power BI** → select your Fabric workspace
2. In Fabric workspace → semantic model → **Schedule refresh** (or rely on
   DirectLake — no scheduled refresh needed when using Fabric Lakehouse shortcuts)

---

## 6. Full Azure Stack Summary

| Layer | Service | File / location |
|---|---|---|
| Orchestration | Azure Data Factory | `azure/adf/pipeline.json` |
| Object storage | ADLS Gen2 (Parquet) | `src/adls_publish.py` |
| Distributed compute | Azure Databricks (PySpark) | `src/medallion_spark.py` |
| Delta Lake | ADLS Gen2 (Delta format) | Databricks notebook step (§2 above) |
| SQL analytics | Microsoft Fabric Warehouse | SQL views (§4 above) |
| BI reporting | Power BI semantic model | DAX measures (§5 above) |
| Transformations | dbt (DuckDB adapter, local) | `dbt_project/` |

### Interview talking points

- **Shortcut (not copy):** Fabric reads Delta directly from ADLS — no ETL pipeline
  between storage and analytics, no data duplication, cost stays in ADLS.
- **DirectLake mode:** When the semantic model uses a Fabric Lakehouse shortcut,
  Power BI reads Parquet files directly instead of importing — sub-second query
  with dataset sizes that would timeout in Import mode.
- **Delta transaction log:** Databricks writes Delta; Fabric reads the log for
  schema changes automatically — no manual schema refresh step.
- **Governance:** Fabric Warehouse views enforce a clean schema boundary between
  raw Delta files and BI consumers — analysts query views, not raw parquet paths.

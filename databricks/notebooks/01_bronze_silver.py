# Databricks notebook source
# MAGIC %md
# MAGIC # Power Outage Risk — Bronze → Silver
# MAGIC
# MAGIC Ingests raw EIA-861 + NOAA Storm Events CSV from ADLS Gen2 and produces
# MAGIC validated, deduplicated Silver Delta tables.
# MAGIC
# MAGIC **Inputs (widgets):**
# MAGIC - `batch_id`      — unique run identifier (auto-generated if blank)
# MAGIC - `adls_account`  — ADLS Gen2 storage account name
# MAGIC - `container`     — ADLS container (default: power-outage)
# MAGIC - `prefix`        — path prefix inside container (default: power-outage)
# MAGIC
# MAGIC **Outputs (Delta tables):**
# MAGIC - `bronze/outage_events/batch_id=<id>/`   — raw CSV as Delta, all strings
# MAGIC - `silver/outage_events/`                 — validated, typed, deduplicated
# MAGIC - `silver/quarantine/`                    — rejected rows with reason code

# COMMAND ----------

import hashlib
from datetime import datetime, timezone
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

# COMMAND ----------

# MAGIC %md ## 0. Parameters

# COMMAND ----------

dbutils.widgets.text("batch_id",     "", "Batch ID (leave blank to auto-generate)")
dbutils.widgets.text("adls_account", "", "ADLS storage account name")
dbutils.widgets.text("container",    "power-outage", "ADLS container")
dbutils.widgets.text("prefix",       "power-outage", "Path prefix")

batch_id    = dbutils.widgets.get("batch_id").strip()
adls_acct   = dbutils.widgets.get("adls_account").strip()
container   = dbutils.widgets.get("container").strip()
prefix      = dbutils.widgets.get("prefix").strip()

if not batch_id:
    ts       = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    batch_id = f"{ts}_{hashlib.sha256(ts.encode()).hexdigest()[:6]}"

base_path   = f"abfss://{container}@{adls_acct}.dfs.core.windows.net/{prefix}"
raw_path    = f"{base_path}/raw/merged_utility_storm_2024.csv"

print(f"batch_id  : {batch_id}")
print(f"base_path : {base_path}")

# COMMAND ----------

# MAGIC %md ## 1. Bronze — land raw CSV as Delta (all strings, append-only)

# COMMAND ----------

US_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA",
    "KS","KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
    "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT",
    "VA","WA","WV","WI","WY",
}

REQUIRED_COLS = [
    "Utility Number", "Utility Name", "State",
    "IEEE_AllEvents_SAIDI_min_per_yr", "IEEE_AllEvents_SAIFI_times_per_yr",
]

NUMERIC_COLS = [
    "IEEE_AllEvents_SAIDI_min_per_yr", "IEEE_AllEvents_SAIFI_times_per_yr",
    "IEEE_AllEvents_CAIDI_min_per_interruption",
    "total_property_damage_usd", "total_crops_damage_usd",
    "INJURIES_DIRECT", "INJURIES_INDIRECT", "DEATHS_DIRECT", "DEATHS_INDIRECT",
    "weather_event_count", "MAGNITUDE",
]

ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

df_raw = (spark.read
          .option("header", True)
          .option("inferSchema", False)   # all strings — raw is untouched
          .csv(raw_path))

df_bronze = (df_raw
    .withColumn("_batch_id",    F.lit(batch_id))
    .withColumn("_ingested_at", F.lit(ingested_at))
    .withColumn("_source_file", F.lit("merged_utility_storm_2024.csv"))
    .withColumn("_row_id",      F.monotonically_increasing_id()))

bronze_out = f"{base_path}/bronze/outage_events"
(df_bronze.write
    .format("delta")
    .mode("append")
    .partitionBy("_batch_id")
    .option("mergeSchema", "true")
    .save(bronze_out))

bronze_rows = df_bronze.count()
print(f"[BRONZE] {bronze_rows:,} rows written → {bronze_out}")

# COMMAND ----------

# MAGIC %md ## 2. Silver — validate, cast, deduplicate

# COMMAND ----------

missing = [c for c in REQUIRED_COLS if c not in df_bronze.columns]
if missing:
    raise ValueError(f"Required columns missing from source: {missing}")

# Filter to 50 US states
df_valid     = df_bronze.filter(F.col("State").isin(list(US_STATES)))
df_quarantine = (df_bronze
    .filter(~F.col("State").isin(list(US_STATES)))
    .withColumn("_quarantine_reason", F.lit("state_not_in_50_us_states")))
quarantined  = df_quarantine.count()

# Type-cast numeric columns
for col in NUMERIC_COLS:
    if col in df_valid.columns:
        df_valid = df_valid.withColumn(col, F.col(col).cast(DoubleType()))

# Deduplicate on data columns (exclude metadata)
data_cols  = [c for c in df_valid.columns if not c.startswith("_")]
df_silver  = df_valid.dropDuplicates(data_cols)
duplicates = df_valid.count() - df_silver.count()
silver_rows = df_silver.count()

# Quality gate — fail before writing if quarantine rate > 1%
quarantine_pct = 100.0 * quarantined / max(bronze_rows, 1)
print(f"[QUALITY] quarantine rate = {quarantine_pct:.4f}%")
if quarantine_pct > 1.0:
    raise RuntimeError(
        f"Quality gate FAILED: {quarantine_pct:.2f}% rows quarantined > 1% limit. "
        f"Silver will NOT be written.")

# Write Silver Delta table
silver_out = f"{base_path}/silver/outage_events"
(df_silver.write
    .format("delta")
    .mode("overwrite")
    .option("mergeSchema", "true")
    .save(silver_out))

# Write quarantine Delta table
if quarantined > 0:
    (df_quarantine.write
        .format("delta")
        .mode("overwrite")
        .option("mergeSchema", "true")
        .save(f"{base_path}/silver/quarantine"))

print(f"[SILVER] {silver_rows:,} rows | {quarantined} quarantined | {duplicates:,} duplicates removed")
print(f"[CHECK ] {bronze_rows} == {silver_rows} + {quarantined} + {duplicates} → "
      f"{'PASS' if bronze_rows == silver_rows + quarantined + duplicates else 'FAIL'}")

# COMMAND ----------

# MAGIC %md ## 3. Push batch_id to downstream notebooks via dbutils

# COMMAND ----------

dbutils.jobs.taskValues.set(key="batch_id",    value=batch_id)
dbutils.jobs.taskValues.set(key="silver_rows", value=silver_rows)
dbutils.jobs.taskValues.set(key="quarantined", value=quarantined)
dbutils.jobs.taskValues.set(key="base_path",   value=base_path)

print(f"batch_id={batch_id} pushed to task values for downstream notebooks.")

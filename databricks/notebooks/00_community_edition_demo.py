# Databricks notebook source
# MAGIC %md
# MAGIC # Power Outage Risk — Community Edition Demo
# MAGIC
# MAGIC Self-contained Bronze → Silver → Gold pipeline using DBFS.
# MAGIC No ADLS or Azure credentials needed — runs on Databricks Community Edition.
# MAGIC
# MAGIC **Before running:**
# MAGIC 1. Upload `merged_utility_storm_2024.csv` to DBFS via
# MAGIC    Data → Add Data → Upload File → drop the CSV
# MAGIC    It lands at `dbfs:/FileStore/tables/merged_utility_storm_2024.csv`
# MAGIC 2. Attach this notebook to a cluster (DBR 13.x or later)
# MAGIC 3. Run All (Cmd + Shift + Enter)

# COMMAND ----------

# MAGIC %md ## 0. Config

# COMMAND ----------

import hashlib, json
from datetime import datetime, timezone
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from pyspark.sql.window import Window

RAW_PATH   = "dbfs:/FileStore/tables/merged_utility_storm_2024.csv"
BASE_PATH  = "dbfs:/power_outage_risk"
LIMIT      = None   # set e.g. 500_000 for a faster demo run; None = full dataset

ts         = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
BATCH_ID   = f"{ts}_{hashlib.sha256(ts.encode()).hexdigest()[:6]}"

US_STATES  = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA",
    "KS","KY","LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
    "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT",
    "VA","WA","WV","WI","WY",
}
REQUIRED_COLS = [
    "Utility Number","Utility Name","State",
    "IEEE_AllEvents_SAIDI_min_per_yr","IEEE_AllEvents_SAIFI_times_per_yr",
]
NUMERIC_COLS = [
    "IEEE_AllEvents_SAIDI_min_per_yr","IEEE_AllEvents_SAIFI_times_per_yr",
    "IEEE_AllEvents_CAIDI_min_per_interruption",
    "total_property_damage_usd","total_crops_damage_usd",
    "INJURIES_DIRECT","INJURIES_INDIRECT","DEATHS_DIRECT","DEATHS_INDIRECT",
    "weather_event_count","MAGNITUDE",
]

DUCKDB_GOLD_BASELINE = 1677   # confirmed from local DuckDB pipeline run

print(f"batch_id : {BATCH_ID}")
print(f"base     : {BASE_PATH}")

# COMMAND ----------

# MAGIC %md ## 1. Bronze — raw CSV → Delta (all strings, append-only)

# COMMAND ----------

df_raw = (spark.read
          .option("header", True)
          .option("inferSchema", False)
          .csv(RAW_PATH))

if LIMIT:
    df_raw = df_raw.limit(LIMIT)

ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
df_bronze = (df_raw
    .withColumn("_batch_id",    F.lit(BATCH_ID))
    .withColumn("_ingested_at", F.lit(ingested_at))
    .withColumn("_source_file", F.lit("merged_utility_storm_2024.csv"))
    .withColumn("_row_id",      F.monotonically_increasing_id()))

bronze_out = f"{BASE_PATH}/bronze/outage_events"
(df_bronze.write
    .format("delta")
    .mode("append")
    .partitionBy("_batch_id")
    .option("mergeSchema", "true")
    .save(bronze_out))

bronze_rows = df_bronze.count()
print(f"[BRONZE] {bronze_rows:,} rows  →  {bronze_out}")

# COMMAND ----------

# MAGIC %md ## 2. Silver — validate, cast, deduplicate, quality gate

# COMMAND ----------

missing = [c for c in REQUIRED_COLS if c not in df_bronze.columns]
assert not missing, f"Missing required columns: {missing}"

df_valid      = df_bronze.filter(F.col("State").isin(list(US_STATES)))
df_quarantine = (df_bronze
    .filter(~F.col("State").isin(list(US_STATES)))
    .withColumn("_quarantine_reason", F.lit("state_not_in_50_us_states")))
quarantined   = df_quarantine.count()

for col in NUMERIC_COLS:
    if col in df_valid.columns:
        df_valid = df_valid.withColumn(col, F.col(col).cast(DoubleType()))

data_cols  = [c for c in df_valid.columns if not c.startswith("_")]
df_silver  = df_valid.dropDuplicates(data_cols)
duplicates = df_valid.count() - df_silver.count()
silver_rows = df_silver.count()

quarantine_pct = 100.0 * quarantined / max(bronze_rows, 1)
print(f"[QUALITY] {quarantine_pct:.4f}% quarantined  (limit: 1%)")
assert quarantine_pct <= 1.0, \
    f"Quality gate FAILED: {quarantine_pct:.2f}% > 1% — Silver will NOT be written"

silver_out = f"{BASE_PATH}/silver/outage_events"
(df_silver.write
    .format("delta")
    .mode("overwrite")
    .option("mergeSchema", "true")
    .save(silver_out))

if quarantined > 0:
    (df_quarantine.write
        .format("delta")
        .mode("overwrite")
        .save(f"{BASE_PATH}/silver/quarantine"))

identity_ok = bronze_rows == silver_rows + quarantined + duplicates
print(f"[SILVER] {silver_rows:,} rows | {quarantined} quarantined | {duplicates:,} duplicates")
print(f"[CHECK ] {bronze_rows} == {silver_rows} + {quarantined} + {duplicates}  →  {'PASS ✓' if identity_ok else 'FAIL ✗'}")
assert identity_ok, "Row-count identity contract broken — investigate medallion logic"

# COMMAND ----------

# MAGIC %md ## 3. Gold — aggregate to 1 row per utility, risk-score, write Delta

# COMMAND ----------

nat_avg = df_silver.agg(
    F.avg("IEEE_AllEvents_SAIDI_min_per_yr").alias("nat_avg_saidi"),
).collect()[0]
nat_avg_saidi = nat_avg["nat_avg_saidi"] or 0.0

df_gold = (df_silver
    .groupBy(
        "Utility Number","Utility Name","State","Ownership","NERC Region",
        "IEEE_AllEvents_SAIDI_min_per_yr",
        "IEEE_AllEvents_SAIFI_times_per_yr",
        "IEEE_AllEvents_CAIDI_min_per_interruption",
    )
    .agg(
        F.count("*").alias("weather_event_count"),
        F.sum(F.coalesce(F.col("total_property_damage_usd"), F.lit(0.0))).alias("total_property_damage_usd"),
        F.sum(F.coalesce(F.col("total_crops_damage_usd"),    F.lit(0.0))).alias("total_crops_damage_usd"),
        F.sum(F.coalesce(F.col("INJURIES_DIRECT"),           F.lit(0.0))).alias("injuries_direct"),
        F.sum(F.coalesce(F.col("DEATHS_DIRECT"),             F.lit(0.0))).alias("deaths_direct"),
    )
    .withColumn("total_damage_usd",
                F.col("total_property_damage_usd") + F.col("total_crops_damage_usd"))
    .withColumn("human_impact_score",
                F.col("injuries_direct") * 0.5 + F.col("deaths_direct") * 2.0)
    .withColumn("risk_score",
                F.least(F.lit(1.0),
                    (F.col("IEEE_AllEvents_SAIDI_min_per_yr") / 600.0) * 0.5
                    + (F.log1p(F.col("weather_event_count")) / 10.0) * 0.3
                    + (F.log1p(F.col("total_damage_usd"))    / 20.0) * 0.2))
    .withColumn("risk_category",
                F.when(F.col("risk_score") > 0.4, "High Risk").otherwise("Standard"))
    .withColumn("high_risk",
                (F.col("risk_score") > 0.4).cast("integer"))
    .withColumn("saidi_vs_national_avg",
                F.col("IEEE_AllEvents_SAIDI_min_per_yr") - F.lit(nat_avg_saidi))
    .withColumn("estimated_annual_loss_usd",
                F.col("IEEE_AllEvents_SAIDI_min_per_yr") / 60.0 * 100_000 * 500.0)
    .withColumn("investment_priority_score",
                F.round(
                    (F.col("estimated_annual_loss_usd") / 1e6) * 0.5
                    + (F.col("total_damage_usd")        / 1e6) * 0.3
                    + F.col("human_impact_score") * 10, 1))
    .withColumn("risk_rank_in_state",
                F.rank().over(Window.partitionBy("State").orderBy(F.desc("risk_score"))))
    .withColumn("saidi_category",
                F.when(F.col("IEEE_AllEvents_SAIDI_min_per_yr") < 100,  "Low (<100 min/yr)")
                 .when(F.col("IEEE_AllEvents_SAIDI_min_per_yr") < 200,  "Moderate (100-200)")
                 .when(F.col("IEEE_AllEvents_SAIDI_min_per_yr") < 400,  "High (200-400)")
                 .otherwise("Critical (400+)"))
)

gold_out = f"{BASE_PATH}/gold/utility_features"
(df_gold.write
    .format("delta")
    .mode("overwrite")
    .option("mergeSchema", "true")
    .save(gold_out))

gold_rows = df_gold.count()
print(f"[GOLD  ] {gold_rows:,} utilities  →  {gold_out}")

# State summary
df_state = (df_gold
    .groupBy("State")
    .agg(
        F.count("*").alias("total_utilities"),
        F.sum("high_risk").alias("high_risk_count"),
        F.round(100.0 * F.sum("high_risk") / F.count("*"), 1).alias("high_risk_pct"),
        F.round(F.avg("IEEE_AllEvents_SAIDI_min_per_yr"), 1).alias("avg_saidi_min_per_yr"),
        F.round(F.sum("estimated_annual_loss_usd") / 1e6, 1).alias("total_est_loss_m_usd"),
    )
    .withColumn("saidi_rank_worst_first",
                F.rank().over(Window.orderBy(F.desc("avg_saidi_min_per_yr"))))
)
(df_state.write
    .format("delta")
    .mode("overwrite")
    .save(f"{BASE_PATH}/gold/state_risk_summary"))

# COMMAND ----------

# MAGIC %md ## 4. Validation — match DuckDB baseline

# COMMAND ----------

row_match = gold_rows == DUCKDB_GOLD_BASELINE
print("=" * 55)
print(f"  PIPELINE COMPLETE   batch={BATCH_ID}")
print("=" * 55)
print(f"  Bronze rows : {bronze_rows:,}")
print(f"  Silver rows : {silver_rows:,}")
print(f"  Quarantined : {quarantined}")
print(f"  Duplicates  : {duplicates:,}")
print(f"  Gold utils  : {gold_rows:,}")
print(f"  DuckDB base : {DUCKDB_GOLD_BASELINE:,}")
print(f"  Row match   : {'PASS ✓' if row_match else f'FAIL ✗  ({gold_rows - DUCKDB_GOLD_BASELINE:+d} rows)'}")
print(f"  Identity    : {'PASS ✓' if identity_ok else 'FAIL ✗'}")
print("=" * 55)

# COMMAND ----------

# MAGIC %md ## 5. Quick SQL — top 10 high-risk utilities

# COMMAND ----------

spark.read.format("delta").load(gold_out).createOrReplaceTempView("gold_utilities")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   `Utility Name`,
# MAGIC   State,
# MAGIC   `NERC Region`,
# MAGIC   ROUND(risk_score, 4)              AS risk_score,
# MAGIC   risk_category,
# MAGIC   ROUND(`IEEE_AllEvents_SAIDI_min_per_yr`, 1)  AS saidi_min_per_yr,
# MAGIC   ROUND(estimated_annual_loss_usd / 1e6, 1)    AS est_loss_m_usd,
# MAGIC   saidi_category
# MAGIC FROM gold_utilities
# MAGIC WHERE risk_category = 'High Risk'
# MAGIC ORDER BY risk_score DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md ## 6. Write manifest to DBFS

# COMMAND ----------

manifest = {
    "batch_id":           BATCH_ID,
    "engine":             "PySpark + Delta Lake",
    "platform":           "Databricks Community Edition",
    "bronze_rows":        bronze_rows,
    "silver_rows":        silver_rows,
    "quarantined":        quarantined,
    "duplicates":         duplicates,
    "gold_rows":          gold_rows,
    "duckdb_baseline":    DUCKDB_GOLD_BASELINE,
    "row_count_match":    row_match,
    "identity_check":     identity_ok,
}
dbutils.fs.put(
    f"{BASE_PATH}/manifest/community_{BATCH_ID}.json",
    json.dumps(manifest, indent=2),
    overwrite=True,
)
print("Manifest written.")
displayHTML(f"<pre>{json.dumps(manifest, indent=2)}</pre>")

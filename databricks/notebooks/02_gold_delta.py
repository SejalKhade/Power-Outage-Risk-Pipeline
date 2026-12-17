# Databricks notebook source
# MAGIC %md
# MAGIC # Power Outage Risk — Gold (Delta Lake)
# MAGIC
# MAGIC Aggregates Silver to one row per utility, adds risk scores and economic impact,
# MAGIC writes the Gold Delta table, and validates row count against the DuckDB baseline.
# MAGIC
# MAGIC **Inputs:** Silver Delta table from notebook 01 (via task values)
# MAGIC **Outputs:**
# MAGIC - `gold/utility_features/`    — 1 row per utility, risk-scored
# MAGIC - `gold/state_risk_summary/`  — state-level aggregation
# MAGIC - `manifest/spark_<batch>.json` — run manifest with identity check

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window
import json

# COMMAND ----------

# MAGIC %md ## 0. Parameters (from upstream task or widgets)

# COMMAND ----------

try:
    batch_id  = dbutils.jobs.taskValues.get(taskKey="01_bronze_silver", key="batch_id")
    base_path = dbutils.jobs.taskValues.get(taskKey="01_bronze_silver", key="base_path")
except Exception:
    # Fallback to widgets when running interactively
    dbutils.widgets.text("batch_id",     "", "Batch ID")
    dbutils.widgets.text("adls_account", "", "ADLS storage account name")
    dbutils.widgets.text("container",    "power-outage", "ADLS container")
    dbutils.widgets.text("prefix",       "power-outage", "Path prefix")
    batch_id  = dbutils.widgets.get("batch_id").strip()
    adls_acct = dbutils.widgets.get("adls_account").strip()
    container = dbutils.widgets.get("container").strip()
    prefix    = dbutils.widgets.get("prefix").strip()
    base_path = f"abfss://{container}@{adls_acct}.dfs.core.windows.net/{prefix}"

print(f"batch_id  : {batch_id}")
print(f"base_path : {base_path}")

# COMMAND ----------

# MAGIC %md ## 1. Load Silver

# COMMAND ----------

df_silver = spark.read.format("delta").load(f"{base_path}/silver/outage_events")
silver_rows = df_silver.count()
print(f"[SILVER] Loaded {silver_rows:,} rows")

# COMMAND ----------

# MAGIC %md ## 2. Aggregate to Gold — one row per utility

# COMMAND ----------

# National average window for SAIDI/SAIFI comparison
nat_avg = df_silver.agg(
    F.avg("IEEE_AllEvents_SAIDI_min_per_yr").alias("nat_avg_saidi"),
    F.avg("IEEE_AllEvents_SAIFI_times_per_yr").alias("nat_avg_saifi"),
).collect()[0]

nat_avg_saidi = nat_avg["nat_avg_saidi"] or 0.0
nat_avg_saifi = nat_avg["nat_avg_saifi"] or 0.0

# Aggregate storm metrics by utility
df_utility = (df_silver
    .groupBy(
        "Utility Number", "Utility Name", "State", "Ownership", "NERC Region",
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
        F.max("MAGNITUDE").alias("max_magnitude"),
    )
)

# Derived columns
df_gold = (df_utility
    .withColumn("total_damage_usd",
                F.col("total_property_damage_usd") + F.col("total_crops_damage_usd"))
    .withColumn("log_total_damage",
                F.log1p(F.col("total_property_damage_usd") + F.col("total_crops_damage_usd")))
    .withColumn("human_impact_score",
                F.col("injuries_direct") * 0.5 + F.col("deaths_direct") * 2.0)

    # Risk score (0–1 composite, normalised)
    .withColumn("saidi_norm",
                F.col("IEEE_AllEvents_SAIDI_min_per_yr") / F.lit(600.0))
    .withColumn("storm_norm",
                F.log1p(F.col("weather_event_count")) / F.lit(10.0))
    .withColumn("damage_norm",
                F.log1p(F.col("total_damage_usd")) / F.lit(20.0))
    .withColumn("risk_score",
                F.least(F.lit(1.0),
                    F.col("saidi_norm") * 0.5
                    + F.col("storm_norm") * 0.3
                    + F.col("damage_norm") * 0.2))
    .withColumn("high_risk",
                (F.col("risk_score") > 0.4).cast("integer"))
    .withColumn("risk_category",
                F.when(F.col("risk_score") > 0.4, "High Risk").otherwise("Standard"))

    # vs national average
    .withColumn("saidi_vs_national_avg",
                F.col("IEEE_AllEvents_SAIDI_min_per_yr") - F.lit(nat_avg_saidi))
    .withColumn("saidi_national_comparison",
                F.when(F.col("IEEE_AllEvents_SAIDI_min_per_yr") > nat_avg_saidi,
                       "Above Average").otherwise("Below Average"))

    # Economic impact (rough proxy: $500/MWh × SAIDI/60 × 100k customers)
    .withColumn("estimated_annual_loss_usd",
                F.col("IEEE_AllEvents_SAIDI_min_per_yr") / 60.0 * 100_000 * 500.0)

    # Investment priority
    .withColumn("investment_priority_score",
                F.round(
                    (F.col("estimated_annual_loss_usd") / 1e6) * 0.5
                    + (F.col("total_damage_usd")        / 1e6) * 0.3
                    + F.col("human_impact_score") * 10, 1))

    # Rank within state
    .withColumn("risk_rank_in_state",
                F.rank().over(Window.partitionBy("State").orderBy(F.desc("risk_score"))))

    # SAIDI category
    .withColumn("saidi_category",
                F.when(F.col("IEEE_AllEvents_SAIDI_min_per_yr") < 100,  "Low (<100 min/yr)")
                 .when(F.col("IEEE_AllEvents_SAIDI_min_per_yr") < 200,  "Moderate (100-200)")
                 .when(F.col("IEEE_AllEvents_SAIDI_min_per_yr") < 400,  "High (200-400)")
                 .otherwise("Critical (400+)"))

    .drop("saidi_norm", "storm_norm", "damage_norm")
)

gold_rows = df_gold.count()
print(f"[GOLD  ] {gold_rows:,} utilities")

# COMMAND ----------

# MAGIC %md ## 3. Write Gold Delta tables

# COMMAND ----------

gold_util_path  = f"{base_path}/gold/utility_features"
gold_state_path = f"{base_path}/gold/state_risk_summary"

(df_gold.write
    .format("delta")
    .mode("overwrite")
    .option("mergeSchema", "true")
    .option("delta.columnMapping.mode", "name")   # allows spaces in column names
    .save(gold_util_path))

# State-level aggregation
df_state = (df_gold
    .groupBy("State")
    .agg(
        F.count("*").alias("total_utilities"),
        F.sum("high_risk").alias("high_risk_count"),
        F.round(100.0 * F.sum("high_risk") / F.count("*"), 1).alias("high_risk_pct"),
        F.round(F.avg("IEEE_AllEvents_SAIDI_min_per_yr"), 1).alias("avg_saidi_min_per_yr"),
        F.round(F.avg("IEEE_AllEvents_SAIFI_times_per_yr"), 2).alias("avg_saifi_times_per_yr"),
        F.sum("weather_event_count").alias("total_storm_events"),
        F.round(F.sum("total_damage_usd") / 1e6, 1).alias("total_storm_damage_m_usd"),
        F.round(F.sum("estimated_annual_loss_usd") / 1e6, 1).alias("total_est_loss_m_usd"),
        F.sum("injuries_direct").alias("total_injuries"),
        F.sum("deaths_direct").alias("total_deaths"),
    )
    .withColumn("saidi_rank_worst_first",
                F.rank().over(Window.orderBy(F.desc("avg_saidi_min_per_yr"))))
)

(df_state.write
    .format("delta")
    .mode("overwrite")
    .option("mergeSchema", "true")
    .save(gold_state_path))

print(f"[GOLD  ] utility_features  → {gold_util_path}")
print(f"[GOLD  ] state_risk_summary → {gold_state_path}")

# COMMAND ----------

# MAGIC %md ## 4. Validation — compare row count to DuckDB baseline

# COMMAND ----------

DUCKDB_GOLD_BASELINE = 1677   # confirmed from DuckDB pipeline run

match = gold_rows == DUCKDB_GOLD_BASELINE
print(f"\n[VALIDATION] Gold rows:      {gold_rows}")
print(f"[VALIDATION] DuckDB baseline: {DUCKDB_GOLD_BASELINE}")
print(f"[VALIDATION] Match:           {'PASS ✓' if match else 'FAIL ✗ — investigate dedup or join logic'}")

if not match:
    print(f"  Difference: {gold_rows - DUCKDB_GOLD_BASELINE:+d} rows")

# COMMAND ----------

# MAGIC %md ## 5. Write manifest

# COMMAND ----------

manifest = {
    "batch_id":           batch_id,
    "engine":             "PySpark + Delta Lake",
    "databricks_runtime": spark.conf.get("spark.databricks.clusterUsageTags.sparkVersion", "unknown"),
    "silver_rows":        silver_rows,
    "gold_rows":          gold_rows,
    "duckdb_baseline":    DUCKDB_GOLD_BASELINE,
    "row_count_match":    match,
    "nat_avg_saidi":      round(nat_avg_saidi, 2),
    "gold_util_path":     gold_util_path,
    "gold_state_path":    gold_state_path,
}

manifest_path = f"{base_path}/manifest/spark_{batch_id}.json"
dbutils.fs.put(manifest_path, json.dumps(manifest, indent=2), overwrite=True)
print(f"[MANIFEST] Written → {manifest_path}")

# COMMAND ----------

dbutils.jobs.taskValues.set(key="gold_rows",  value=gold_rows)
dbutils.jobs.taskValues.set(key="row_match",  value=match)
dbutils.jobs.taskValues.set(key="batch_id",   value=batch_id)
print("Task values set for downstream notification task.")

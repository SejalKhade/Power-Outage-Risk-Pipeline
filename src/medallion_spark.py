"""
medallion_spark.py
──────────────────
PySpark implementation of the Bronze → Silver transformation.
Mirrors the DuckDB logic in src/medallion.py for distributed processing.

When to use this vs DuckDB:
  - DuckDB (medallion.py)      : single machine, < 50 GB, fastest for one node
  - PySpark (this file)        : cluster / cloud (EMR, Databricks), > 50 GB datasets

Usage:
    python -m src.medallion_spark --raw data/raw/merged_utility_storm_2024.csv
    spark-submit src/medallion_spark.py --raw data/raw/merged_utility_storm_2024.csv
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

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


def new_batch_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    h  = hashlib.sha256(ts.encode()).hexdigest()[:6]
    return f"{ts}_{h}"


def build_bronze_silver_spark(raw_csv: str, data_dir: str = "data",
                               batch_id: str | None = None, limit: int | None = None):
    """
    Bronze: land raw CSV as Parquet, all columns as strings, append-only.
    Silver: validate, type-cast, deduplicate, filter to 50 US states.
    """
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType

    spark = (SparkSession.builder
             .appName("PowerOutageMedallion")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.memory", "4g")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    batch_id    = batch_id or new_batch_id()
    ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    raw         = Path(raw_csv)

    print(f"\n{'='*55}")
    print(f"  SPARK MEDALLION PIPELINE   batch={batch_id}")
    print(f"{'='*55}")

    # ── BRONZE ────────────────────────────────────────────────────────
    print("\n[BRONZE] Reading raw CSV as strings...")
    df_raw = spark.read.option("header", True).csv(str(raw))
    if limit:
        df_raw = df_raw.limit(limit)

    df_bronze = (df_raw
        .withColumn("_batch_id",     F.lit(batch_id))
        .withColumn("_ingested_at",  F.lit(ingested_at))
        .withColumn("_source_file",  F.lit(raw.name))
        .withColumn("_row_id",       F.monotonically_increasing_id()))

    bronze_path = Path(data_dir) / "bronze_spark" / "outage_events" / f"batch_{batch_id}"
    bronze_path.mkdir(parents=True, exist_ok=True)
    df_bronze.write.mode("overwrite").parquet(str(bronze_path))
    bronze_rows = df_bronze.count()
    print(f"[BRONZE] Landed {bronze_rows:,} rows → {bronze_path}")

    # ── SILVER ────────────────────────────────────────────────────────
    print("\n[SILVER] Validating and transforming...")

    # 1. Check required columns exist
    missing = [c for c in REQUIRED_COLS if c not in df_bronze.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # 2. Filter to 50 US states — quarantine the rest
    states_list = list(US_STATES)
    df_valid     = df_bronze.filter(F.col("State").isin(states_list))
    df_quarantine = df_bronze.filter(~F.col("State").isin(states_list))
    quarantined  = df_quarantine.count()

    # 3. Cast numeric columns
    for col in NUMERIC_COLS:
        if col in df_valid.columns:
            df_valid = df_valid.withColumn(col, F.col(col).cast(DoubleType()))

    # 4. Remove exact duplicates (excluding metadata columns)
    data_cols    = [c for c in df_valid.columns if not c.startswith("_")]
    df_deduped   = df_valid.dropDuplicates(data_cols)
    duplicates   = df_valid.count() - df_deduped.count()

    # 5. Write Silver
    silver_path = Path(data_dir) / "silver_spark"
    silver_path.mkdir(parents=True, exist_ok=True)
    df_deduped.write.mode("overwrite").parquet(str(silver_path / "outage_events.parquet"))
    silver_rows = df_deduped.count()

    # 6. Write quarantine
    if quarantined > 0:
        df_quarantine = df_quarantine.withColumn("_quarantine_reason",
                                                  F.lit("state_not_in_50_us_states"))
        df_quarantine.write.mode("overwrite").parquet(
            str(silver_path / "quarantine.parquet"))

    print(f"[SILVER] {silver_rows:,} rows | {quarantined} quarantined | {duplicates:,} duplicates removed")

    # ── Manifest ──────────────────────────────────────────────────────
    manifest = {
        "batch_id":    batch_id,
        "engine":      "PySpark",
        "spark_version": spark.version,
        "bronze_rows": bronze_rows,
        "silver_rows": silver_rows,
        "quarantined": quarantined,
        "duplicates_removed": duplicates,
        "identity_check": {
            "passed": bronze_rows == silver_rows + quarantined + duplicates,
            "formula": f"{bronze_rows} == {silver_rows} + {quarantined} + {duplicates}"
        }
    }

    import json
    manifest_dir = Path(data_dir) / "manifest"
    manifest_dir.mkdir(exist_ok=True)
    (manifest_dir / f"spark_run_{batch_id}.json").write_text(
        json.dumps(manifest, indent=2))

    print(f"\n[DONE] Identity check: {manifest['identity_check']['passed']}")
    print(f"       {manifest['identity_check']['formula']}")

    spark.stop()
    return manifest


def main():
    ap = argparse.ArgumentParser(description="PySpark Bronze→Silver pipeline")
    ap.add_argument("--raw",      default="data/raw/merged_utility_storm_2024.csv")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--limit",    type=int, default=None, help="Dev only: first N rows")
    a  = ap.parse_args()
    build_bronze_silver_spark(a.raw, a.data_dir, limit=a.limit)


if __name__ == "__main__":
    main()

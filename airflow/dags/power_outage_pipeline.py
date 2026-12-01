"""
power_outage_pipeline.py
────────────────────────
Apache Airflow DAG for the Power Outage Risk Pipeline.
Mirrors the Prefect flow in src/flows.py for teams using Airflow as their
orchestration platform (common in enterprise / cloud environments).

DAG schedule: daily at 06:00 UTC (matches new EIA-861 data publication cadence)

Tasks:
  1. validate_source      — check raw CSV exists and is readable
  2. land_bronze          — ingest raw CSV, write Parquet batch
  3. build_silver         — validate, deduplicate, quarantine bad rows
  4. quality_gate         — fail DAG if quarantine rate > 1%
  5. build_gold           — aggregate to utility level, add risk scores
  6. run_dbt_transforms   — apply dbt Silver + Gold models
  7. publish_s3           — upload all layers to Amazon S3
  8. notify_completion    — log run summary (extend with Slack/email alert)

Requirements:
    pip install apache-airflow apache-airflow-providers-amazon

Run locally (no full Airflow install needed):
    airflow standalone
    airflow dags trigger power_outage_risk_pipeline
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.trigger_rule import TriggerRule

# ── Default args ──────────────────────────────────────────────────────────────
DEFAULT_ARGS = {
    "owner":            "sejal.khade",
    "depends_on_past":  False,
    "retries":          2,
    "retry_delay":      timedelta(seconds=30),
    "retry_exponential_backoff": True,
    "email_on_failure": False,
}

RAW_CSV   = os.getenv("POWER_OUTAGE_RAW_CSV", "data/raw/merged_utility_storm_2024.csv")
DATA_DIR  = os.getenv("POWER_OUTAGE_DATA_DIR", "data")
S3_BUCKET = os.getenv("AWS_BUCKET", "")
S3_REGION = os.getenv("AWS_REGION", "us-east-2")
MAX_QUARANTINE_PCT = float(os.getenv("MAX_QUARANTINE_PCT", "1.0"))


# ── Task functions ────────────────────────────────────────────────────────────

def validate_source(**context):
    """Check the raw CSV exists and log its size."""
    from pathlib import Path
    p = Path(RAW_CSV)
    if not p.exists():
        raise FileNotFoundError(f"Raw file not found: {p.absolute()}")
    size_gb = p.stat().st_size / 1e9
    print(f"Source validated: {p.name} ({size_gb:.2f} GB)")
    context["ti"].xcom_push(key="source_file", value=str(p.absolute()))
    context["ti"].xcom_push(key="source_bytes", value=p.stat().st_size)


def land_bronze(**context):
    """Ingest raw CSV → Bronze Parquet (append-only batch)."""
    import sys
    sys.path.insert(0, ".")
    from src.medallion import build_bronze, new_batch_id
    import duckdb
    from pathlib import Path

    batch_id    = new_batch_id()
    ingested_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    con         = duckdb.connect(str(Path(DATA_DIR) / ".work.duckdb"))
    out_dir     = Path(DATA_DIR) / "bronze" / "outage_events"
    result      = build_bronze(con, Path(RAW_CSV), out_dir, batch_id, ingested_at, None)
    con.close()

    context["ti"].xcom_push(key="batch_id",    value=batch_id)
    context["ti"].xcom_push(key="bronze_path", value=result["path"])
    context["ti"].xcom_push(key="bronze_rows", value=result["rows"])
    print(f"Bronze landed: {result['rows']:,} rows  batch={batch_id}")


def build_silver(**context):
    """Validate, type-cast, deduplicate → Silver Parquet + quarantine."""
    import sys
    sys.path.insert(0, ".")
    from src.medallion import build_silver
    import duckdb
    from pathlib import Path

    bronze_path = context["ti"].xcom_pull(key="bronze_path")
    con         = duckdb.connect(str(Path(DATA_DIR) / ".work.duckdb"))
    result      = build_silver(con, bronze_path, Path(DATA_DIR) / "silver")
    con.close()

    context["ti"].xcom_push(key="silver_rows",   value=result["rows"])
    context["ti"].xcom_push(key="quarantined",   value=result["quarantined"])
    context["ti"].xcom_push(key="silver_path",   value=result["path"])
    print(f"Silver: {result['rows']:,} rows | {result['quarantined']} quarantined | "
          f"{result['duplicates_removed']:,} duplicates removed")


def quality_gate(**context):
    """Fail the DAG if quarantine rate exceeds the threshold."""
    bronze_rows = context["ti"].xcom_pull(key="bronze_rows")
    quarantined = context["ti"].xcom_pull(key="quarantined")
    pct         = 100.0 * quarantined / max(bronze_rows, 1)
    print(f"Quarantine rate: {pct:.4f}% (limit: {MAX_QUARANTINE_PCT}%)")
    if pct > MAX_QUARANTINE_PCT:
        raise ValueError(
            f"Quality gate FAILED: {pct:.2f}% quarantined > {MAX_QUARANTINE_PCT}% limit. "
            f"Gold layer was NOT built.")
    print(f"Quality gate PASSED: {pct:.4f}% < {MAX_QUARANTINE_PCT}%")


def build_gold(**context):
    """Aggregate Silver → Gold utility features + risk scores."""
    import sys
    sys.path.insert(0, ".")
    from src.medallion import build_gold
    import duckdb
    from pathlib import Path

    silver_path = context["ti"].xcom_pull(key="silver_path")
    con         = duckdb.connect(str(Path(DATA_DIR) / ".work.duckdb"))
    result      = build_gold(con, silver_path, Path(DATA_DIR) / "gold")
    con.close()

    context["ti"].xcom_push(key="gold_utilities", value=result.get("utilities"))
    print(f"Gold built: {result.get('utilities')} utilities")


def publish_s3(**context):
    """Upload Bronze / Silver / Gold layers to Amazon S3."""
    if not S3_BUCKET:
        print("AWS_BUCKET not set — skipping S3 publish")
        return
    import sys
    sys.path.insert(0, ".")
    from src import s3_publish

    batch_id = context["ti"].xcom_pull(key="batch_id")
    result   = s3_publish.publish(DATA_DIR, S3_BUCKET, batch_id, "power-outage", S3_REGION)
    print(f"Published {len(result['objects'])} objects to s3://{S3_BUCKET}")


def notify_completion(**context):
    """Log run summary. Extend this to send Slack / email alerts."""
    ti          = context["ti"]
    batch_id    = ti.xcom_pull(key="batch_id")
    bronze_rows = ti.xcom_pull(key="bronze_rows")
    silver_rows = ti.xcom_pull(key="silver_rows")
    quarantined = ti.xcom_pull(key="quarantined")
    utilities   = ti.xcom_pull(key="gold_utilities")

    summary = (
        f"\n{'='*50}\n"
        f"  PIPELINE COMPLETE\n"
        f"{'='*50}\n"
        f"  Batch:       {batch_id}\n"
        f"  Bronze rows: {bronze_rows:,}\n"
        f"  Silver rows: {silver_rows:,}\n"
        f"  Quarantined: {quarantined}\n"
        f"  Utilities:   {utilities}\n"
        f"  S3 bucket:   {S3_BUCKET or 'not configured'}\n"
        f"{'='*50}"
    )
    print(summary)
    # To add Slack notification:
    # SlackWebhookOperator(task_id="slack", http_conn_id="slack_conn", message=summary)


# ── DAG definition ────────────────────────────────────────────────────────────
with DAG(
    dag_id            = "power_outage_risk_pipeline",
    description       = "Bronze → Silver → Gold → S3 for Power Outage Risk Analysis",
    default_args      = DEFAULT_ARGS,
    schedule_interval = "0 6 * * *",   # daily at 06:00 UTC
    start_date        = datetime(2026, 1, 1),
    catchup           = False,
    max_active_runs   = 1,
    tags              = ["data-engineering", "medallion", "power-outage", "s3"],
) as dag:

    t_validate = PythonOperator(
        task_id="validate_source",
        python_callable=validate_source,
    )

    t_bronze = PythonOperator(
        task_id="land_bronze",
        python_callable=land_bronze,
    )

    t_silver = PythonOperator(
        task_id="build_silver",
        python_callable=build_silver,
    )

    t_gate = PythonOperator(
        task_id="quality_gate",
        python_callable=quality_gate,
    )

    t_gold = PythonOperator(
        task_id="build_gold",
        python_callable=build_gold,
    )

    t_dbt = BashOperator(
        task_id="run_dbt_transforms",
        bash_command=(
            "cd dbt_project && "
            "dbt run --profiles-dir . --target dev --select silver gold"
        ),
    )

    t_s3 = PythonOperator(
        task_id="publish_s3",
        python_callable=publish_s3,
        retries=3,
        retry_delay=timedelta(seconds=10),
    )

    t_notify = PythonOperator(
        task_id="notify_completion",
        python_callable=notify_completion,
        trigger_rule=TriggerRule.ALL_SUCCESS,
    )

    # ── Task dependencies ─────────────────────────────────────────────
    t_validate >> t_bronze >> t_silver >> t_gate >> t_gold >> t_dbt >> t_s3 >> t_notify

"""
adls_publish.py
───────────────
Publish the Bronze / Silver / Gold layers to Azure Data Lake Storage Gen2.
Mirrors s3_publish.py — same medallion layout, same sanitisation logic, different cloud.

LAYOUT (Hive-partitioned, Synapse Analytics / Azure Databricks friendly):

    abfss://<container>@<account>.dfs.core.windows.net/<prefix>/
        bronze/outage_events/batch_id=<id>/part-0.parquet
        silver/outage_events/batch_id=<id>/outage_events.parquet
        silver/quarantine/batch_id=<id>/quarantine.parquet
        gold/utility_features/batch_id=<id>/utility_features.parquet
        gold/state_risk_summary/batch_id=<id>/state_risk_summary.parquet
        manifest/run_<id>.json

Credentials are resolved in this order (standard Azure SDK DefaultAzureCredential):
  1. AZURE_CLIENT_ID / AZURE_TENANT_ID / AZURE_CLIENT_SECRET  (service principal)
  2. Managed Identity (when running on AKS, ACI, App Service)
  3. Azure CLI (az login)
  4. VS Code / DevTools credential

Alternatively, pass a connection string via AZURE_STORAGE_CONNECTION_STRING or
ADLS_ACCOUNT_KEY to bypass the credential chain (useful in local dev).

Usage:
    # via environment variables
    export ADLS_ACCOUNT_NAME=myadlsaccount
    export ADLS_CONTAINER=power-outage
    python -m src.adls_publish --data-dir data --batch-id <id>

    # or programmatically
    from src.adls_publish import publish
    result = publish("data", "myadlsaccount", "power-outage", batch_id, prefix="power-outage")

Requirements:
    pip install azure-storage-blob azure-identity
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import duckdb


# ── Column sanitisation (shared logic with s3_publish) ─────────────────────────

def snake(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return s or "col"


def sanitized_copy(src: Path, dst: Path) -> list[tuple[str, str]]:
    """Write src Parquet to dst with snake_case, de-duplicated column names.
    Returns [(col_name, synapse_type)] for DDL generation."""
    _SYNAPSE_TYPES = {
        "VARCHAR": "nvarchar(4000)", "DOUBLE": "float", "BIGINT": "bigint",
        "INTEGER": "int", "BOOLEAN": "bit", "DATE": "date", "FLOAT": "real",
        "SMALLINT": "smallint",
    }
    con = duckdb.connect()
    try:
        cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{src.as_posix()}')").fetchall()
        seen: dict[str, int] = {}
        select, schema = [], []
        for name, dtype, *_ in cols:
            new = snake(name)
            if new in seen:
                seen[new] += 1
                new = f"{new}_{seen[new]}"
            else:
                seen[new] = 0
            base = dtype.split("(")[0].upper()
            stype = "datetime2" if base.startswith("TIMESTAMP") else _SYNAPSE_TYPES.get(base, "nvarchar(4000)")
            select.append(f'"{name}" AS {new}')
            schema.append((new, stype))
        con.execute(
            f"COPY (SELECT {', '.join(select)} FROM read_parquet('{src.as_posix()}')) "
            f"TO '{dst.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
        )
        return schema
    finally:
        con.close()


# ── Upload plan (same tables as S3) ────────────────────────────────────────────

def _plan(data_dir: Path, batch_id: str) -> list[dict]:
    d = Path(data_dir)
    items = [
        dict(local=next((d / "bronze" / "outage_events").glob(f"batch_{batch_id}/part-0.parquet"), None),
             layer="bronze", table="outage_events", name="part-0.parquet", sanitize=False),
        dict(local=d / "silver" / "outage_events.parquet", layer="silver", table="outage_events",
             name="outage_events.parquet", sanitize=True),
        dict(local=d / "silver" / "quarantine.parquet", layer="silver", table="quarantine",
             name="quarantine.parquet", sanitize=True),
        dict(local=d / "gold" / "utility_features.parquet", layer="gold", table="utility_features",
             name="utility_features.parquet", sanitize=True),
        dict(local=d / "gold" / "state_risk_summary.parquet", layer="gold", table="state_risk_summary",
             name="state_risk_summary.parquet", sanitize=True),
    ]
    return [i for i in items if i["local"] is not None and Path(i["local"]).exists()]


# ── Azure credential resolution ─────────────────────────────────────────────────

def _service_client(account_name: str):
    """Return a DataLakeServiceClient using the best available credential."""
    from azure.storage.blob import BlobServiceClient

    conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if conn_str:
        return BlobServiceClient.from_connection_string(conn_str)

    account_key = os.environ.get("ADLS_ACCOUNT_KEY")
    if account_key:
        url = f"https://{account_name}.blob.core.windows.net"
        return BlobServiceClient(account_url=url, credential=account_key)

    from azure.identity import DefaultAzureCredential
    url = f"https://{account_name}.blob.core.windows.net"
    return BlobServiceClient(account_url=url, credential=DefaultAzureCredential())


def _upload_file(container_client, local_path: Path, blob_name: str) -> int:
    """Upload a local file to ADLS and return the blob size in bytes."""
    blob = container_client.get_blob_client(blob_name)
    with open(local_path, "rb") as fh:
        blob.upload_blob(fh, overwrite=True)
    props = blob.get_blob_properties()
    return props.size


# ── Main publish entry point ────────────────────────────────────────────────────

def publish(
    data_dir: str | Path,
    account_name: str,
    container: str,
    batch_id: str,
    prefix: str = "power-outage",
    client=None,
) -> dict:
    """
    Upload every pipeline layer that exists for this batch to ADLS Gen2.
    Verifies each blob's byte count after upload.

    Returns a result dict with the same schema as s3_publish.publish() so the
    Airflow / Prefect tasks can treat AWS and Azure interchangeably.
    """
    svc = client or _service_client(account_name)
    container_client = svc.get_container_client(container)

    # Create container if it doesn't exist
    try:
        container_client.create_container()
    except Exception:
        pass  # already exists

    prefix = prefix.strip("/")
    uploaded, schemas = [], {}

    with tempfile.TemporaryDirectory() as tmp:
        for item in _plan(Path(data_dir), batch_id):
            src = Path(item["local"])
            if item["sanitize"]:
                clean = Path(tmp) / f"{item['layer']}_{item['table']}.parquet"
                schemas[f"{item['layer']}_{item['table']}"] = sanitized_copy(src, clean)
                src = clean

            blob_name = (
                f"{prefix}/{item['layer']}/{item['table']}/"
                f"batch_id={batch_id}/{item['name']}"
            )
            size = _upload_file(container_client, src, blob_name)
            if size != src.stat().st_size:
                raise RuntimeError(
                    f"Upload verification failed for {blob_name}: "
                    f"blob={size} local={src.stat().st_size}"
                )
            uploaded.append({
                "blob": blob_name,
                "bytes": size,
                "layer": item["layer"],
                "table": item["table"],
                "url": f"abfss://{container}@{account_name}.dfs.core.windows.net/{blob_name}",
            })

        # Upload manifest
        manifest = Path(data_dir) / "manifest" / f"run_{batch_id}.json"
        if manifest.exists():
            blob_name = f"{prefix}/manifest/run_{batch_id}.json"
            size = _upload_file(container_client, manifest, blob_name)
            uploaded.append({
                "blob": blob_name,
                "bytes": size,
                "layer": "manifest",
                "table": "manifest",
                "url": f"abfss://{container}@{account_name}.dfs.core.windows.net/{blob_name}",
            })

    return {
        "account": account_name,
        "container": container,
        "prefix": prefix,
        "batch_id": batch_id,
        "objects": uploaded,
        "schemas": schemas,
    }


# ── Synapse Analytics DDL ───────────────────────────────────────────────────────

def synapse_ddl(result: dict, database: str = "PowerOutageRisk") -> list[str]:
    """
    Generate CREATE EXTERNAL TABLE statements for Azure Synapse Analytics
    (serverless SQL pool). Points at the ADLS Gen2 paths published above.

    Run these in Synapse Studio → Develop → SQL script.
    """
    account  = result["account"]
    container = result["container"]
    prefix   = result["prefix"]
    batch_id = result["batch_id"]
    stmts    = [f"CREATE DATABASE IF NOT EXISTS [{database}]"]

    for name, cols in result["schemas"].items():
        layer, table = name.split("_", 1)
        location = (
            f"abfss://{container}@{account}.dfs.core.windows.net"
            f"/{prefix}/{layer}/{table}/batch_id={batch_id}/"
        )
        col_sql = ",\n    ".join(f"[{c}] {t} 1 NOT NULL" for c, t in cols)
        stmts.append(
            f"CREATE EXTERNAL TABLE [{database}].[{layer}_{table}] (\n"
            f"    {col_sql}\n"
            f")\n"
            f"WITH (\n"
            f"    LOCATION = '{location}',\n"
            f"    DATA_SOURCE = PowerOutageADLS,\n"
            f"    FILE_FORMAT = ParquetFormat\n"
            f");"
        )
    return stmts


# ── CLI ─────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Publish pipeline layers to Azure Data Lake Storage Gen2")
    ap.add_argument("--data-dir",  default="data",           help="Local data directory")
    ap.add_argument("--account",   default=os.environ.get("ADLS_ACCOUNT_NAME", ""),
                    help="ADLS storage account name (or set ADLS_ACCOUNT_NAME)")
    ap.add_argument("--container", default=os.environ.get("ADLS_CONTAINER", "power-outage"),
                    help="ADLS container name")
    ap.add_argument("--batch-id",  required=True,            help="Batch ID to publish")
    ap.add_argument("--prefix",    default="power-outage",   help="Path prefix inside container")
    ap.add_argument("--synapse-ddl", action="store_true",    help="Print Synapse DDL after upload")
    a = ap.parse_args()

    if not a.account:
        ap.error("--account is required (or set ADLS_ACCOUNT_NAME)")

    result = publish(a.data_dir, a.account, a.container, a.batch_id, a.prefix)
    print(f"\nUploaded {len(result['objects'])} blobs to "
          f"abfss://{a.container}@{a.account}.dfs.core.windows.net/{a.prefix}/")
    for obj in result["objects"]:
        print(f"  {obj['layer']:8s}  {obj['bytes']:>10,} bytes  {obj['blob']}")

    if a.synapse_ddl:
        print("\n--- Synapse DDL ---")
        for stmt in synapse_ddl(result):
            print(stmt)


if __name__ == "__main__":
    main()

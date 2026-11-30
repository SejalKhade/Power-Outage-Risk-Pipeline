# AWS run evidence

- Run at (UTC): 2026-11-30 21:49:57
- Result: **PASS**
- Region: `us-east-2`   Bucket: `pow***`   Prefix: `power-outage`   Batch: `20261130T214908Z_100ced`
- Rows published (limit=200000): bronze 200,000, silver 147,975

## Row counts: run manifest vs Athena

| Table | Manifest | Athena | Match |
|---|---:|---:|:---:|
| silver_outage_events | 147,975 | 147,975 | yes |
| silver_quarantine | 0 | 0 | yes |
| gold_utility_features | 142 | 142 | yes |

## Objects in S3

- `power-outage/bronze/outage_events/batch_id=20261130T214908Z_100ced/part-0.parquet` (982,431 bytes)
- `power-outage/silver/outage_events/batch_id=20261130T214908Z_100ced/outage_events.parquet` (952,060 bytes)
- `power-outage/silver/quarantine/batch_id=20261130T214908Z_100ced/quarantine.parquet` (1,035 bytes)
- `power-outage/gold/utility_features/batch_id=20261130T214908Z_100ced/utility_features.parquet` (17,848 bytes)
- `power-outage/gold/state_risk_summary/batch_id=20261130T214908Z_100ced/state_risk_summary.parquet` (716 bytes)
- `power-outage/manifest/run_20261130T214908Z_100ced.json` (4,664 bytes)

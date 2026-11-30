import os, sys
sys.path.insert(0, '.')
from src import s3_publish

bucket = os.environ["AWS_BUCKET"]
region = os.environ.get("AWS_REGION", "us-east-2")
batch_id = "20261002T230045Z_88a673"

result = s3_publish.publish("data", bucket, batch_id, "power-outage", region)
print(f"Uploaded {len(result['objects'])} objects to s3://{bucket}")
for o in result["objects"]:
    print(f"  {o['key']} ({o['bytes']:,} bytes)")

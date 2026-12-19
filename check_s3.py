"""Inspect the course CSV in memory without saving a local copy."""
import os
import sys
from itertools import combinations

import boto3
import pandas as pd
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

BUCKET = "mlops26-course-bucket"
KEY = "prepared/listings.csv"


def main():
    if not all(os.getenv(k) for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")):
        sys.exit("Missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY")
    client = boto3.client(
        "s3", endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2}),
    )
    try:
        response = client.get_object(Bucket=BUCKET, Key=KEY)
        with response["Body"] as body:
            data = pd.read_csv(body, encoding="utf-8-sig")
    except ClientError as error:
        sys.exit(error.response["Error"]["Code"])
    except BotoCoreError as error:
        sys.exit(type(error).__name__)
    print("HTTP", response["ResponseMetadata"]["HTTPStatusCode"])
    print("Object size (bytes)", response["ContentLength"])
    print("Rows and columns", data.shape)
    print("Rows per snapshot", data.snapshot_date.value_counts(dropna=False).to_dict())
    print("Unique listings", data.listing_id.nunique())
    print("Exact duplicate rows", data.duplicated().sum())
    print("Duplicate listing/date pairs", data.duplicated(["listing_id", "snapshot_date"]).sum())
    ids = {date: set(group.listing_id) for date, group in data.groupby("snapshot_date")}
    for first, second in combinations(ids, 2):
        print("Shared listings", first, second, len(ids[first] & ids[second]))
    print("Missing values", data.isna().sum().to_dict())
    print("Price statistics", data.price.describe().to_dict())


if __name__ == "__main__":
    main()

import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC + CATEGORICAL


def read_s3_csv():
    required = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ValueError("Не заданы переменные: " + ", ".join(missing))

    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2}),
    )
    response = client.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with response["Body"] as stream:
        return pd.read_csv(stream, encoding="utf-8-sig", parse_dates=["snapshot_date"])


def split_by_date(data, date):
    rows = data.loc[data["snapshot_date"] == date]
    if rows.empty or rows["price"].isna().any():
        raise ValueError(f"Нет данных или пропущена цена за {date}")
    return rows[FEATURES], rows["price"]


def build_pipeline():
    preprocessor = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    model = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=2
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def main():
    data = read_s3_csv().drop_duplicates()
    X_train, y_train = split_by_date(data, "2026-03-21")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print(f"Train: {len(X_train)}")

    for name, date in [("Validation", "2026-06-19"), ("Test", "2026-09-17")]:
        X, y = split_by_date(data, date)
        prediction = pipeline.predict(X)
        mae = mean_absolute_error(y, prediction)
        rmse = root_mean_squared_error(y, prediction)
        print(f"{name}: {len(X)}, MAE={mae:.2f}, RMSE={rmse:.2f}")

    path = Path(os.getenv("MODEL_PATH", "model.pkl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)
    print(f"Модель сохранена: {path}")


if __name__ == "__main__":
    main()

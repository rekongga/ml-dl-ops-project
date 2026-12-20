import pickle
from pathlib import Path

import pandas as pd

from train import read_s3_csv, split_by_date


if __name__ == "__main__":
    with Path("model.pkl").open("rb") as file:
        pipeline = pickle.load(file)
    data = read_s3_csv().drop_duplicates()
    folder = Path("examples")
    folder.mkdir(exist_ok=True)
    for date in ["2026-06-19", "2026-09-17"]:
        X, _ = split_by_date(data, date)
        prices = pipeline.predict(X).round(2)
        pd.DataFrame({"predicted_price": prices}).to_csv(folder / f"{date}.csv", index=False)

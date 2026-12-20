import io
import json
import pickle
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import train
from api import app


@pytest.fixture
def listing():
    return json.loads((Path(__file__).parents[1] / "request.json").read_text())


@pytest.fixture
def data(listing):
    rows = [dict(listing, beds=beds, price=100 + i * 10, listing_id=i)
            for i, beds in enumerate([1, 2, None, 4, 5, 6])]
    return pd.DataFrame(rows).assign(snapshot_date=pd.Timestamp("2026-03-21"))


@pytest.fixture
def pipeline(data):
    X, y = train.split_by_date(data, "2026-03-21")
    return train.build_pipeline().set_params(
        model__n_estimators=3, model__min_samples_leaf=1, model__n_jobs=1
    ).fit(X, y)


def test_read_s3(monkeypatch, data):
    for key in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]:
        monkeypatch.setenv(key, "test")
    client = Mock()
    client.get_object.return_value = {"Body": io.BytesIO(data.to_csv(index=False).encode())}
    monkeypatch.setattr(train.boto3, "client", Mock(return_value=client))
    frame = train.read_s3_csv()
    client.get_object.assert_called_once_with(Bucket="test", Key="test")
    X, y = train.split_by_date(frame, "2026-03-21")
    assert list(X.columns) == train.FEATURES
    assert y.tolist() == data.price.tolist()
    with pytest.raises(ValueError):
        train.split_by_date(frame, "2026-09-17")


def test_pipeline(data, pipeline):
    X = data[train.FEATURES].copy()
    X.loc[0, "room_type"] = "Unknown"
    transformed = pipeline.named_steps["preprocessor"].transform(X)
    assert np.isfinite(transformed).all()
    assert transformed[2, train.NUMERIC.index("beds")] == 4
    assert pipeline.predict(X).shape == (len(X),)


def test_pickle(tmp_path, pipeline, data):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(pipeline))
    loaded = pickle.loads(path.read_bytes())
    X = data[train.FEATURES]
    np.testing.assert_allclose(loaded.predict(X), pipeline.predict(X))


def test_predict(monkeypatch, tmp_path, pipeline, listing):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(pipeline))
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as client:
        response = client.post("/predict", json=listing)
        expected = pipeline.predict(pd.DataFrame([listing]))[0]
        assert response.status_code == 200
        assert response.json() == {"predicted_price": round(float(expected), 2)}
        assert client.post("/predict", json={}).status_code == 422

import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("MODEL_PATH", "model.pkl"))
    with path.open("rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title="London Airbnb", lifespan=lifespan)


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    accommodates: int = Field(gt=0)
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: int | None = Field(default=None, ge=0)
    beds: int | None = Field(default=None, ge=0)
    minimum_nights: int | None = Field(default=None, gt=0)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"model_loaded": hasattr(app.state, "model")}


@app.post("/predict")
def predict(listing: Listing):
    row = pd.DataFrame([listing.model_dump()])
    price = app.state.model.predict(row)[0]
    return {"predicted_price": round(float(price), 2)}

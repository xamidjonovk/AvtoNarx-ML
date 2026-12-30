"""Read-only local model service. No client inputs are persisted here."""

import json
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .features import ART, CAT, DATA, TARGET, YEAR, interval, load_models, predict
from .market import adjust, load_market

app = FastAPI(title="AvtoBaho", version="1.1")
market = load_market()
cfg = json.loads((ART / "config.json").read_text())
metrics = json.loads((ART / "metrics.json").read_text())
model = load_models(ART, cfg)
training = pd.read_csv(DATA / "train.csv", dtype={c: "string" for c in CAT})
pairs = training.groupby(["brand", "model"]).indices
catalog = {}
for brand, name in pairs:
    catalog.setdefault(brand, []).append(name)


class Vehicle(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    brand: str = Field(min_length=1, max_length=80)
    model: str = Field(min_length=1, max_length=100)
    allow_unseen: bool = False
    year: int = Field(ge=1960, le=YEAR)
    mileage_km: int = Field(ge=0, le=1000000)
    engine_l: float = Field(ge=0, le=8)
    fuel_type: str
    transmission: str
    body_type: str
    color: str
    condition: str
    region: str
    owners: int = Field(ge=1, le=4)


@app.get("/api/options")
def options():
    return {
        "models": catalog,
        "categories": cfg["categories"],
        "year": YEAR,
        "coverage": metrics["coverage"],
        "market_as_of": market[2]["as_of"],
    }


def series(data, key):
    result = data.groupby(key)[TARGET].agg(["size", "median"])
    return [
        {"x": int(x), "y": round(row["median"]), "n": int(row["size"])}
        for x, row in result.iterrows()
    ]


@app.post("/api/predict")
def estimate(vehicle: Vehicle):
    car = vehicle.model_dump()
    allow_unseen = car.pop("allow_unseen")
    for field, values in [("brand", catalog), ("model", catalog.get(car["brand"], []))]:
        value = " ".join(unicodedata.normalize("NFKC", car[field]).split())
        if not value or "|" in value:
            raise HTTPException(422, "Marka va model nomini tekshiring.")
        if field == "model":
            values = catalog.get(car["brand"], [])
        car[field] = next(
            (v for v in values if v.casefold() == value.casefold()), value
        )
    key = (car["brand"], car["model"])
    if key not in pairs and not allow_unseen:
        raise HTTPException(422, "Marka va model bir-biriga mos emas.")
    for name, values in cfg["categories"].items():
        if name != "brand" and car[name] not in values:
            raise HTTPException(422, "Tanlangan qiymat ro‘yxatda yo‘q.")
    if vehicle.fuel_type == "Electric" and vehicle.engine_l != 0:
        raise HTTPException(
            422, "Elektromobil uchun dvigatel hajmini 0 qilib kiriting."
        )
    if vehicle.fuel_type != "Electric" and vehicle.engine_l < 0.1:
        raise HTTPException(422, "Dvigatel hajmini kiriting.")
    value = predict(model, cfg, pd.DataFrame([car]))
    meta = {
        "method": "XGBoost",
        "brand": car["brand"],
        "model": car["model"],
        "known": key in pairs,
    }
    if key not in pairs:
        warning = (
            ("Bu model" if car["brand"] in catalog else "Bu marka")
            + " treningda uchramagan. Baho boshqa avtomobillar xususiyatlariga asoslangan. Ishonchliligi past."
        )
        return {
            **meta,
            "price": round(value[0]),
            "low": None,
            "high": None,
            "n": 0,
            "years": [],
            "mileage": [],
            "notes": [warning],
        }
    df = training.iloc[pairs[key]]
    notes = []
    if len(df) < 25 or vehicle.model == "Other":
        notes.append(
            "Bu modelga oid aniq misollar kam. Bahoni ehtiyotkorlik bilan talqin qiling."
        )
    if not df.year.min() <= vehicle.year <= df.year.max():
        notes.append(
            "Tanlangan yil ushbu modelning treningdagi yillari oralig‘idan tashqarida."
        )
    if (
        vehicle.fuel_type not in df.fuel_type.values
        or vehicle.body_type not in df.body_type.values
    ):
        notes.append(
            "Ushbu yoqilg‘i yoki kuzov turi bu model uchun treningda uchramagan."
        )
    if vehicle.year <= YEAR - 10 and vehicle.mileage_km < 1000:
        notes.append(
            "Bu yil uchun masofa juda kam. Kilometrni to‘liq yozganingizni tekshiring."
        )
    if vehicle.engine_l > df.engine_l.max() + 0.1:
        notes.append("Dvigatel hajmi treningdagi shu model namunalaridan kattaroq.")
    lo, hi = interval(value, cfg["calibration"])
    updated = adjust(market, car, value)
    if updated:
        pool = market[1]
        df = pool[pool.model == car["model"]]
    years = series(df, "year")
    bins = (df.mileage_km // 25000) * 25000
    mileage = series(df, bins)
    return {
        **meta,
        "price": round(value[0]),
        "low": round(lo[0]),
        "high": round(hi[0]),
        "n": len(df),
        "years": years,
        "mileage": mileage,
        "notes": notes,
        **(updated or {}),
    }


@app.get("/api/metrics")
@lru_cache(maxsize=1)
def performance():
    preds = pd.read_csv(ART / "test_predictions.csv")
    hist, edges = np.histogram(
        100 * (preds.predicted_usd / preds[TARGET] - 1), bins=np.arange(-100, 105, 5)
    )
    return {
        **metrics,
        "market": market[2],
        "actual": preds[TARGET].tolist(),
        "predicted": preds.predicted_usd.round().astype(int).tolist(),
        "histogram": {
            "counts": hist.tolist(),
            "x": edges[:-1].tolist(),
            "excluded": int(len(preds) - sum(hist)),
        },
    }


@app.get("/api/results")
def results():
    return FileResponse(ART / "test_predictions.csv", filename="avtobaho-test.csv")

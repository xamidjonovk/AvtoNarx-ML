"""OLX adjustments for brand/model pairs outside the original five series."""

import json

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import ART, DATA, TARGET
from .market import SNAPSHOT, inputs

EXTRA = DATA / "olx_fleet_2026_12.csv"
WEIGHTS = ART / "fleet.ubj"
REPORT = ART / "fleet.json"


def collection():
    rows = pd.read_csv(EXTRA)
    previous = pd.read_csv(SNAPSHOT)
    # These two models did not qualify for the initial correction.
    previous = previous[previous.model.isin(["Spark", "Damas"])]
    return pd.concat([rows, previous], ignore_index=True)


def load_fleet():
    booster = xgb.Booster()
    booster.load_model(WEIGHTS)
    booster.set_param({"nthread": 2})
    return booster, collection(), json.loads(REPORT.read_text())


def neighbors(row, pool):
    """Only compare like configurations. Adjacent years carry lower weights."""
    if row.condition not in {"Excellent", "Good", "Average"}:
        return None
    bodies = (
        {"SUV", "Crossover"}
        if row.body_type in {"SUV", "Crossover"}
        else {row.body_type}
    )
    pool = pool[
        (pool.brand == row.brand)
        & (pool.model == row.model)
        & (pool.region == row.region)
        & (pool.transmission == row.transmission)
        & (pool.fuel_type == row.fuel_type)
        & pool.body_type.isin(bodies)
        & (abs(pool.engine_l - row.engine_l) < 0.101)
        & (abs(pool.year - row.year) <= 1)
        & (abs(pool.mileage_km - row.mileage_km) <= max(45000, row.mileage_km * 0.5))
    ]
    if len(pool) < 3 or not (pool.year == row.year).any():
        return None
    distance = (
        abs(pool.mileage_km - row.mileage_km) / max(18000, 0.2 * row.mileage_km)
        + 1.3 * abs(pool.year - row.year)
        + 0.25 * (pool.condition != row.condition)
        + 0.12 * (pool.color != row.color)
        + 0.1 * (pool.owners.fillna(row.owners) != row.owners)
    )
    nearest = distance.nsmallest(12)
    prices = pool.loc[nearest.index, TARGET].to_numpy()
    weights = 1 / (0.6 + nearest.to_numpy()) ** 1.5
    order = np.argsort(prices)
    idx = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return float(prices[order[idx]]), len(prices)


def alternatives(booster, pool, rows, base, categories):
    bias = booster.predict(inputs(rows, base, categories))
    corrected = base * np.exp(np.clip(bias, -0.30, 0.30))
    options = np.column_stack([base, base, base])
    counts = np.zeros(len(rows), dtype=int)
    for i, row in enumerate(rows.itertuples()):
        match = neighbors(row, pool)
        if match:
            median, counts[i] = match
            options[i, 1:] = corrected[i], median
    return options, counts


def estimate_fleet(state, car, base):
    booster, pool, report = state
    key = car["brand"] + "|" + car["model"]
    weights = report["weights"].get(key)
    if not weights or car["region"] != "Tashkent":
        return None
    values, counts = alternatives(
        booster, pool, pd.DataFrame([car]), base, report["categories"]
    )
    if not counts[0]:
        return None
    price = float(values[0] @ weights)
    factor = np.exp(report["q80"])
    return {
        "price": round(price),
        "low": round(price / factor),
        "high": round(price * factor),
        "method": "OLX median" if weights[2] == 1 else "XGBoost + OLX",
        "market": {
            "as_of": report["as_of"],
            "count": int(counts[0]),
            "median": round(values[0, 2]),
            "year_window": 1,
        },
    }

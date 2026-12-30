"""Compare recent local offers and correct systematic errors of the base ensemble."""

import json

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import ART, DATA, TARGET, matrix

SNAPSHOT = DATA / "olx_2026_12.csv"
REPORT = ART / "market.json"
BOOSTER = ART / "market.ubj"


def load_market():
    booster = xgb.Booster()
    booster.load_model(BOOSTER)
    booster.set_param({"nthread": 2})
    return booster, pd.read_csv(SNAPSHOT), json.loads(REPORT.read_text())


def inputs(rows, base, categories):
    x = rows[["year", "mileage_km", "engine_l", "owners"]].astype(float).copy()
    x["base"] = np.log(base)
    for col, values in categories.items():
        x[col] = pd.Categorical(
            rows[col].where(rows[col].isin(values)), categories=values
        )
    return matrix(x)


def comparable(row, pool):
    if row.condition not in ("Good", "Excellent", "Average"):
        return None
    candidates = pool[
        (pool.brand == row.brand)
        & (pool.region == row.region)
        & (pool.model == row.model)
        & (pool.body_type == row.body_type)
        & (pool.transmission == row.transmission)
        & (abs(pool.engine_l - row.engine_l) <= 0.11)
        & (pool.fuel_type == row.fuel_type)
    ]
    # Avoid borrowing a different generation from another production year.
    year = candidates[candidates.year == row.year]
    gap = abs(year.mileage_km - row.mileage_km)
    year = year[gap <= max(40000, row.mileage_km * 0.4)]
    if len(year) < 3:
        return None
    distance = (
        gap.loc[year.index] / 15000
        + 0.25 * (year.condition != row.condition)
        + 0.12 * (year.color != row.color)
        + 0.1 * (year.owners.fillna(row.owners) != row.owners)
    )
    nearest = distance.nsmallest(12)
    prices = year.loc[nearest.index, TARGET].to_numpy()
    weights = 1 / (0.35 + nearest.to_numpy()) ** 1.5
    order = np.argsort(prices)
    median = prices[
        order[np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]
    ]
    return float(median), len(prices)


def candidates(booster, pool, rows, base, categories):
    """Each row has three alternatives: base, corrected base, comparable median."""
    adjustment = booster.predict(inputs(rows, base, categories))
    corrected = base * np.exp(np.clip(adjustment, -0.3, 0.3))
    counts = np.zeros(len(rows), dtype=int)
    predictions = np.column_stack([base, base, base])
    for i, row in enumerate(rows.itertuples()):
        match = comparable(row, pool)
        if match is not None:
            median, counts[i] = match
            predictions[i, 1:] = corrected[i], median
    return predictions, counts


def adjust(market, car, base):
    booster, pool, meta = market
    weights = meta["weights"].get(car["model"])
    if (
        not weights
        or weights[0] == 1
        or car["brand"] != "Chevrolet"
        or car["region"] != "Tashkent"
    ):
        return None
    values, counts = candidates(
        booster, pool, pd.DataFrame([car]), base, meta["categories"]
    )
    if not counts[0]:
        return None
    price = float(values[0] @ weights)
    factor = np.exp(meta["q80"])
    return {
        "price": round(price),
        "low": round(price / factor),
        "high": round(price * factor),
        "method": "XGBoost + OLX" if weights[2] < 1 else "OLX median",
        "market": {
            "as_of": meta["as_of"],
            "count": int(counts[0]),
            "median": round(values[0, 2]),
        },
    }

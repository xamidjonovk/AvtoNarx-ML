"""Deterministic input checks and group-wise out-of-fold price features."""

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DATA = ROOT / "data"
TARGET = "price_usd"
CAT = [
    "brand",
    "model",
    "fuel_type",
    "transmission",
    "body_type",
    "color",
    "condition",
    "region",
]
NUM = ["year", "mileage_km", "engine_l", "owners"]
FEATURES = CAT + NUM
YEAR = 2026  # reference year of the snapshot, fixed for reproducible inference
SEED = 42


def clean(raw):
    df = raw[FEATURES + [TARGET]].copy()
    audit = {"input": len(df), "missing": int(df.isna().sum().sum())}
    for c in CAT:
        df[c] = (
            df[c]
            .astype("string")
            .str.normalize("NFKC")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .replace("", pd.NA)
        )
    for c in NUM + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    invalid = (
        ~df[TARGET].gt(0)
        | ~df.year.between(1886, YEAR + 1)
        | (df.year % 1 != 0)
        | df.brand.isna()
        | df.model.isna()
    )
    audit["invalid_rows"] = int(invalid.sum())
    df = df.loc[~invalid].copy()
    ev = df.fuel_type.eq("Electric").fillna(False)
    audit["electric_zero"] = int((ev & df.engine_l.eq(0)).sum())
    audit["engine_unknown"] = int((~ev & df.engine_l.eq(0)).sum())
    df.loc[ev, "engine_l"] = 0
    df.loc[~ev & ~df.engine_l.between(0.1, 16), "engine_l"] = np.nan
    df.loc[(df.owners < 1) | (df.owners % 1 != 0), "owners"] = np.nan
    df.loc[df.mileage_km < 0, "mileage_km"] = np.nan
    df[CAT] = df[CAT].fillna("Other")
    audit["duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    audit["retained"] = len(df)
    audit["profiles"] = int(df[FEATURES].drop_duplicates().shape[0])
    audit["low_mileage"] = int(((df.year <= YEAR - 10) & (df.mileage_km < 1000)).sum())
    audit["review_fuel"] = int(
        ((df.year < 2000) & df.fuel_type.isin(["Hybrid", "Electric"])).sum()
    )
    return df, audit


def groups(df):
    return pd.util.hash_pandas_object(df[FEATURES], index=False).to_numpy()


def split(df, fractions=(0.7, 0.2, 0.1), seed=SEED):
    """Shuffle whole feature profiles. Fill rounding gaps with smaller groups."""
    assert np.isclose(sum(fractions), 1)
    ids, inverse, counts = np.unique(
        groups(df), return_inverse=True, return_counts=True
    )
    order = np.random.default_rng(seed).permutation(len(ids))
    labels = np.full(len(ids), len(fractions) - 1, dtype=int)
    start = 0
    for label, frac in enumerate(fractions[:-1]):
        need = round(len(df) * frac)
        for i in range(start, len(order)):
            if need == 0:
                break
            g = order[i]
            if counts[g] <= need:
                labels[g] = label
                need -= counts[g]
                order[i], order[start] = order[start], order[i]
                start += 1
        if need:
            raise ValueError("Guruhlarni berilgan nisbatda ajratib bo‘lmadi")
    parts = [
        df.loc[labels[inverse] == i]
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
        for i in range(len(fractions))
    ]
    assert sum(len(np.unique(groups(p))) for p in parts) == len(ids)
    return parts


def keys(df):
    pair = df.brand.astype(str) + "|" + df.model.astype(str)
    return {
        "make": df.brand,
        "series": pair,
        "generation": pair + "|" + (df.year // 4).astype(int).astype(str),
        "vintage": pair + "|" + df.year.astype(int).astype(str),
    }


def fit_encoder(df):
    log_price = np.log(df[TARGET])
    enc = {"global": float(log_price.median()), "levels": {}}
    for name, key in keys(df).items():
        stats = log_price.groupby(key).agg(["median", "size"])
        enc["levels"][name] = {c: stats[c].to_dict() for c in stats}
    return enc


def price_features(df, enc):
    result = {}
    prior = enc["global"]
    for name, key in keys(df).items():
        level = enc["levels"][name]
        n = key.map(level["size"]).fillna(0)
        median = key.map(level["median"]).fillna(prior)
        # Weakly represented categories borrow strength from their parent.
        weight = n / (n + {"make": 4, "series": 2, "generation": 3, "vintage": 4}[name])
        prior = prior + weight * (median - prior)
        result[name + "_log"] = prior
        result[name + "_count"] = n
    return pd.DataFrame(result, index=df.index)


def cross_fit(train):
    folds = groups(train) % 5
    return pd.concat(
        [
            price_features(train[folds == i], fit_encoder(train[folds != i]))
            for i in range(5)
        ]
    ).sort_index()


def transform(df, config, encoded=None):
    x = df[NUM].astype(float).copy()
    for c, values in config["categories"].items():
        x[c] = pd.Categorical(df[c], categories=values)
    x["km_per_year"] = x.mileage_km / (YEAR + 1 - x.year).clip(lower=1)
    x["suspect_km"] = ((x.year <= YEAR - 10) & (x.mileage_km < 1000)).astype(int)
    if encoded is None:
        encoded = price_features(df, config["encoder"])
    return pd.concat([x, encoded], axis=1)


def matrix(x, y=None):
    return xgb.DMatrix(x, label=y, enable_categorical=True, nthread=4)


def predict(booster, config, df):
    return np.exp(booster.predict(matrix(transform(df, config))).astype(float))


def interval(pred, calibration):
    quantiles = np.asarray(calibration["q"])[
        np.searchsorted(calibration["edges"], pred, side="right")
    ]
    return pred * np.exp(-quantiles), pred * np.exp(quantiles)

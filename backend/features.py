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


def reference_stats(df):
    make = df.brand.astype(str)
    pair = make + "|" + df.model.astype(str)
    ref = {}
    for c, k in [("name", pair), ("brand", make)]:
        by_y = df.groupby([k, df.year])[TARGET].agg(["mean", "size"])
        ref[c] = {
            str(key) + "|" + str(int(y)): [float(a), int(n)]
            for (key, y), (a, n) in zip(by_y.index, by_y.values)
        }
    return ref


def nearby(df, enc):
    make = df.brand.astype(str)
    pair = make + "|" + df.model.astype(str)
    result = {}
    for name, field in [("name", pair), ("brand", make)]:
        key = field + "|" + df.year.astype(int).astype(str)
        ref = enc["ref"][name]
        table = {}
        for val in key.unique():
            k, y = val.rsplit("|", 1)
            n = s = 0
            for offset in range(-5, 6):
                row = ref.get(k + "|" + str(int(y) + offset))
                if not row:
                    continue
                w = row[1] * 0.38 ** abs(offset)
                n += w
                s += w * row[0]
            if n:
                table[val] = s / n
        result[name + "_local"] = key.map(table)
    return pd.DataFrame(result, index=df.index)


def fit_encoder(df):
    log_price = np.log(df[TARGET])
    enc = {"global": float(log_price.median()), "levels": {}}
    for name, key in keys(df).items():
        stats = log_price.groupby(key).agg(["median", "size"])
        enc["levels"][name] = {c: stats[c].to_dict() for c in stats}
    enc["ref"] = reference_stats(df)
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
    return pd.concat([pd.DataFrame(result, index=df.index), nearby(df, enc)], axis=1)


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
        x[c] = pd.Categorical(df[c].where(df[c].isin(values)), categories=values)
    x["km_per_year"] = x.mileage_km / (YEAR + 1 - x.year).clip(lower=1)
    x["suspect_km"] = ((x.year <= YEAR - 10) & (x.mileage_km < 1000)).astype(int)
    if encoded is None:
        encoded = price_features(df, config["encoder"])
    return pd.concat([x, encoded], axis=1)


def matrix(x, y=None):
    return xgb.DMatrix(x, label=y, enable_categorical=True, nthread=4)


def matrices(x):
    return [matrix(x.drop(columns=["brand_local", "name_local"])), matrix(x)]


def invert(values, power):
    return np.maximum(values.astype(float), 0.01) ** (1 / power) * 10000


def combine(outputs, weight):
    base, middle, upper = outputs
    mix = np.clip((base - 12000) / 30000, 0, 1)
    return base + mix * (weight * upper + (1 - weight) * middle - base)


def component_predictions(models, config, dmat, fraction=1.0):
    results = []
    for spec, replicas in zip(config["specs"], models, strict=True):
        inputs = dmat[int(spec["local"])]
        end = max(1, round(fraction * spec["rounds"]))
        values = [
            invert(m.predict(inputs, iteration_range=(0, end)), spec["power"])
            for m in replicas
        ]
        results.append(np.mean(values, axis=0))
    return results


def predict(booster, config, df):
    outputs = component_predictions(booster, config, matrices(transform(df, config)))
    return combine(outputs, config["weight"])


def load_models(folder, config):
    models = []
    for spec in config["specs"]:
        replicas = []
        for filename in spec["files"]:
            booster = xgb.Booster()
            booster.load_model(folder / filename)
            booster.set_param({"nthread": 4})
            replicas.append(booster)
        models.append(replicas)
    return models


def interval(pred, calibration):
    quantiles = np.asarray(calibration["q"])[
        np.searchsorted(calibration["edges"], pred, side="right")
    ]
    return pred * np.exp(-quantiles), pred * np.exp(quantiles)

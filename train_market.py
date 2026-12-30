"""Train a second-stage XGBoost and choose its blend using grouped validation."""

import json

import numpy as np
import pandas as pd
import xgboost as xgb

from backend.features import ART, DATA, FEATURES, SEED, TARGET, load_models, predict
from backend.market import BOOSTER, REPORT, SNAPSHOT, candidates, inputs

PROFILE = ["model", "year", "mileage_km"]
CUTOFF = "2026-12-28"


def keys(rows, cols):
    return pd.MultiIndex.from_frame(rows[cols])


def partition(rows, historical):
    # Dates of the old collection are unknown. Exclude possible reposts in the test.
    eligible = rows.listed >= CUTOFF
    for fields in (["price_usd"], ["color", "transmission", "region"]):
        cols = PROFILE + fields
        eligible &= ~keys(rows, cols).isin(keys(historical, cols))
    test = rows[eligible]
    dev = rows[(rows.listed < CUTOFF) & ~keys(rows, PROFILE).isin(keys(test, PROFILE))]
    return dev, test


def fit(rows, categories):
    x = inputs(rows, rows.base, categories)
    x.set_label(np.log(rows[TARGET] / rows.base).clip(-0.45, 0.45))
    return xgb.train(
        {
            "objective": "reg:squarederror",
            "max_depth": 3,
            "eta": 0.07,
            "min_child_weight": 6,
            "reg_lambda": 4,
            "nthread": 2,
            "seed": SEED,
            "tree_method": "hist",
        },
        x,
        num_boost_round=55,
    )


def score(y, p):
    return {
        "mae": float(np.mean(abs(p - y))),
        "mape": float(100 * np.mean(abs(p / y - 1))),
        "median_error": float(np.median(abs(p - y))),
        "n": len(y),
    }


def select(dev, categories):
    folds = pd.util.hash_pandas_object(dev[PROFILE], index=False).to_numpy() % 5
    preds = np.zeros((len(dev), 3))
    n = np.zeros(len(dev), int)
    for i in range(5):
        tr, va = dev[folds != i], dev[folds == i]
        preds[folds == i], n[folds == i] = candidates(
            fit(tr, categories), tr, va, va.base.to_numpy(), categories
        )
    options = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.25, 0.25, 0.5],
            [0.0, 0.5, 0.5],
            [0.0, 0.25, 0.75],
            [0.0, 0.0, 1.0],
        ]
    )
    choices = preds @ options.T
    y = dev[TARGET].to_numpy()
    weights = {}
    errors = []
    for name in sorted(dev.model.unique()):
        mask = (dev.model == name).to_numpy() & (n > 0)
        # Require local evidence, otherwise trust the original ensemble.
        if mask.sum() < 8:
            continue
        maes = np.abs(choices[mask] - y[mask, None]).mean(axis=0)
        best = maes.argmin()
        if maes[best] >= 0.98 * maes[0]:
            continue
        weights[name] = options[best].tolist()
        errors.extend(abs(np.log(y[mask] / choices[mask, best])))
        print(name, mask.sum(), maes.round(), weights[name])
    if not errors:
        raise ValueError("No validated improvement from local prices")
    return weights, float(np.quantile(errors, 0.8, method="higher"))


def main():
    df = pd.read_csv(SNAPSHOT)
    cfg = json.loads((ART / "config.json").read_text())
    df["base"] = predict(load_models(ART, cfg), cfg, df[FEATURES])
    dev, test = partition(df, pd.read_csv(DATA / "cleaned.csv"))
    categories = {
        k: sorted(dev[k].unique())
        for k in ("model", "condition", "color", "transmission", "fuel_type")
    }
    weights, q = select(dev, categories)
    values, counts = candidates(
        fit(dev, categories), dev, test, test.base.to_numpy(), categories
    )
    w = np.array([weights.get(m, [1, 0, 0]) for m in test.model])
    active = (counts > 0) & (w[:, 0] < 1)
    p = np.sum(values * w, axis=1)
    y, base = test[TARGET].to_numpy(), test.base.to_numpy()
    report = {
        "as_of": df.listed.max(),
        "cutoff": CUTOFF,
        "total": len(df),
        "development": len(dev),
        "weights": weights,
        "categories": categories,
        "q80": q,
        "baseline": score(y, base),
        "updated": score(y, p),
        "matched_baseline": score(y[active], base[active]),
        "matched_updated": score(y[active], p[active]),
    }
    print({k: v for k, v in report.items() if k != "categories"})
    if not active.any() or report["updated"]["mae"] >= report["baseline"]["mae"]:
        raise ValueError("Holdout gate failed. Current production files unchanged.")
    # Refit with the full snapshot only after evaluation. Never tune on held-out prices.
    fit(df, categories).save_model(BOOSTER)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

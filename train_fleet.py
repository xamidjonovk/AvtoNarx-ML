"""Validate the additional OLX series independently of the first market snapshot."""

import json

import numpy as np
import pandas as pd

from backend.features import ART, DATA, FEATURES, TARGET, load_models, predict
from backend.fleet import EXTRA, REPORT, WEIGHTS, alternatives, collection
from train_market import fit, keys, score

PROFILE = ["brand", "model", "year", "mileage_km"]
BLENDS = np.array(
    [
        [1, 0, 0],
        [0.5, 0.5, 0],
        [0, 1, 0],
        [0.5, 0, 0.5],
        [0.25, 0.25, 0.5],
        [0, 0.5, 0.5],
        [0, 0, 1],
    ]
)


def split_fleet(rows, history):
    # Last fifth of new listings per series. Do not split ties across the cutoff.
    new = rows.olx_id.isin(pd.read_csv(EXTRA).olx_id)
    cutoff = (
        rows[new]
        .groupby(["brand", "model"])
        .listed.apply(lambda s: sorted(s)[int(len(s) * 0.8)])
    )
    boundary = rows.join(cutoff.rename("boundary"), on=["brand", "model"]).boundary
    eligible = new & (rows.listed >= boundary)
    for fields in ([TARGET], ["color", "transmission", "region"]):
        cols = PROFILE + fields
        eligible &= ~keys(rows, cols).isin(keys(history, cols))
    test = rows[eligible]
    dev = rows[
        (rows.listed < boundary) & ~keys(rows, PROFILE).isin(keys(test, PROFILE))
    ]
    return dev, test


def series(rows):
    return rows.brand + "|" + rows.model


def validate(dev, categories):
    groups = pd.util.hash_pandas_object(dev[PROFILE], index=False).to_numpy() % 5
    values = np.zeros((len(dev), 3))
    counts = np.zeros(len(dev), int)
    for i in range(5):
        train, valid = dev[groups != i], dev[groups == i]
        values[groups == i], counts[groups == i] = alternatives(
            fit(train, categories), train, valid, valid.base.to_numpy(), categories
        )
    predictions = values @ BLENDS.T
    y = dev[TARGET].to_numpy()
    weights, audit, residuals = {}, {}, []
    names = series(dev)
    for key in sorted(names.unique()):
        valid = (names == key).to_numpy() & (counts > 0)
        audit[key] = {"matched": int(valid.sum())}
        if valid.sum() < 8:
            continue
        mae = np.abs(predictions[valid] - y[valid, None]).mean(axis=0)
        mape = np.abs(predictions[valid] / y[valid, None] - 1).mean(axis=0)
        best = int(np.argmin(mae / mae[0] + mape / mape[0]))
        audit[key].update(base_mae=round(mae[0], 2), candidate_mae=round(mae[best], 2))
        if mae[best] < 0.97 * mae[0] and mape[best] < mape[0]:
            weights[key] = BLENDS[best].tolist()
            residuals.extend(abs(np.log(y[valid] / predictions[valid, best])))
    if not residuals:
        raise ValueError("No improvement across validation folds")
    return weights, audit, float(np.quantile(residuals, 0.8, method="higher"))


def main():
    rows = collection()
    cfg = json.loads((ART / "config.json").read_text())
    rows["base"] = predict(load_models(ART, cfg), cfg, rows[FEATURES])
    dev, test = split_fleet(rows, pd.read_csv(DATA / "cleaned.csv"))
    categories = {
        c: sorted(dev[c].unique())
        for c in ("brand", "model", "condition", "color", "transmission", "fuel_type")
    }
    weights, audit, q = validate(dev, categories)
    print(audit, weights)
    values, counts = alternatives(
        fit(dev, categories), dev, test, test.base.to_numpy(), categories
    )
    blend = np.array([weights.get(k, [1, 0, 0]) for k in series(test)])
    active = (counts > 0) & (blend[:, 0] < 1)
    if not active.any():
        raise ValueError("Insufficient holdout coverage")
    y, base = test[TARGET].to_numpy(), test.base.to_numpy()
    p = (values * blend).sum(axis=1)
    report = {
        "as_of": rows.listed.max(),
        "new": len(pd.read_csv(EXTRA)),
        "development": len(dev),
        "categories": categories,
        "weights": weights,
        "validation": audit,
        "q80": q,
        "baseline": score(y, base),
        "updated": score(y, p),
        "matched_baseline": score(y[active], base[active]),
        "matched_updated": score(y[active], p[active]),
        "holdout": {},
    }
    for k in sorted(series(test).unique()):
        mask = (series(test) == k).to_numpy()
        report["holdout"][k] = {
            "baseline": score(y[mask], base[mask]),
            "updated": score(y[mask], p[mask]),
            "active": int(active[mask].sum()),
        }
    print(
        {
            k: v
            for k, v in report.items()
            if k not in ("validation", "weights", "categories", "holdout")
        }
    )
    if any(report["updated"][k] >= report["baseline"][k] for k in ("mae", "mape")):
        raise ValueError("Holdout gate failed")
    # Block activation on unsupported series or a local regression. Keep the
    # holdout figures for the frozen candidate, before this release decision.
    report["candidate_weights"] = weights
    report["weights"] = {
        k: blend
        for k, blend in weights.items()
        if (sample := report["holdout"].get(k))
        and sample["active"] >= 3
        and sample["updated"]["mae"] < sample["baseline"]["mae"]
        and sample["updated"]["mape"] < sample["baseline"]["mape"]
    }
    if not report["weights"]:
        raise ValueError("No series passed release checks")
    fit(rows, categories).save_model(WEIGHTS)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

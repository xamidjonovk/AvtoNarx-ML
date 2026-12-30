"""Train on 70%, select and calibrate on 10%, evaluate once on the remaining 20%."""

import json
import math
from hashlib import sha256

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import xgboost as xgb
from plotly.subplots import make_subplots

from backend.features import (
    ART,
    CAT,
    DATA,
    ROOT,
    SEED,
    TARGET,
    clean,
    cross_fit,
    fit_encoder,
    interval,
    matrices,
    combine,
    component_predictions,
    predict,
    split,
    transform,
)


def dump(name, obj):
    (ART / name).write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def scores(actual, pred):
    actual = np.asarray(actual, dtype=float)
    diff = np.abs(actual - pred)
    return {
        "n": len(actual),
        "mae": float(diff.mean()),
        "median": float(np.median(diff)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "r2": float(1 - np.sum(diff**2) / np.sum((actual - actual.mean()) ** 2))
        if np.ptp(actual)
        else None,
        "mape": float(100 * np.mean(diff / actual)),
        "mdape": float(100 * np.median(diff / actual)),
        "within20": float(100 * np.mean(diff / actual <= 0.2)),
    }


def calibrate(y, pred):
    edges = [4000, 8000, 15000, 30000, 60000]
    err = np.abs(np.log(y / pred))
    bands = np.searchsorted(edges, pred, side="right")
    q = []
    for i in range(len(edges) + 1):
        e = np.sort(err[bands == i])
        if len(e) < 30:
            e = np.sort(err)
        q.append(float(e[math.ceil(0.8 * (len(e) + 1)) - 1]))
    return {"edges": edges, "q": q}


def train_models(train, valid, config):
    dt = matrices(transform(train, config, cross_fit(train)))
    dv = matrices(transform(valid, config))
    y = train[TARGET].to_numpy()
    yv = valid[TARGET].to_numpy()
    specs = []
    models = []
    # Depth and round limits were checked on three grouped folds within training.
    for i, (power, depth, child, reg, rounds) in enumerate(
        [(0.25, 5, 4, 3, 240), (0.60, 5, 6, 6, 160), (0.75, 4, 4, 3, 150)]
    ):
        local = i == 2
        inputs = dt[int(local)]
        inputs.set_label((y / 10000) ** power)
        replicas = []
        files = []
        for seed in [42, 73, 123]:
            params = dict(
                objective="reg:squarederror",
                tree_method="hist",
                max_depth=depth,
                eta=0.07,
                min_child_weight=child,
                reg_lambda=reg,
                subsample=0.85,
                colsample_bytree=0.9,
                seed=seed,
                nthread=4,
            )
            replicas.append(
                xgb.train(params, inputs, num_boost_round=rounds, verbose_eval=False)
            )
            files.append(f"xgb_{i}_{seed}.ubj")
        models.append(replicas)
        specs.append(
            dict(power=power, depth=depth, rounds=rounds, files=files, local=local)
        )
    config["specs"] = specs
    pv = component_predictions(models, config, dv)
    pt = component_predictions(models, config, dt)
    trials = []
    for w in [0.20, 0.35, 0.50, 0.65, 0.80]:
        valid_scores = scores(yv, combine(pv, w))
        train_scores = scores(y, combine(pt, w))
        trials.append(dict(weight=w, train=train_scores, validation=valid_scores))
    best = min(trials, key=lambda t: t["validation"]["rmse"])
    config["weight"] = best["weight"]
    curve = {"train": [], "validation": []}
    for step in range(1, 21):
        for name, dm, labels in [("train", dt, y), ("validation", dv, yv)]:
            outputs = component_predictions(models, config, dm, step / 20)
            preds = combine(outputs, config["weight"])
            curve[name].append(scores(labels, preds)["rmse"])
    return models, dict(
        best=best, trials=trials, train=best["train"], curve=curve, specs=specs
    )


def offline_report(stats, predictions):
    t = stats["test"]
    fig = make_subplots(
        rows=2,
        cols=2,
        vertical_spacing=0.19,
        horizontal_spacing=0.13,
        subplot_titles=[
            "E’lon narxi va prognoz (USD, log shkala)",
            "Nisbiy xatolar (−100% dan +100% gacha)",
            "O‘qitish jarayoni (RMSE, USD)",
            "Narx guruhlari bo‘yicha MAE (USD)",
        ],
    )
    blue = "#2563eb"
    fig.add_trace(
        go.Scattergl(
            x=predictions[TARGET],
            y=predictions.predicted_usd,
            mode="markers",
            marker=dict(color=blue, size=4, opacity=0.35),
            name="Test",
            text=predictions.brand + " " + predictions.model,
            hovertemplate="%{text}<br>E’lon $%{x:,.0f}<br>Prognoz $%{y:,.0f}<extra></extra>",
        ),
        1,
        1,
    )
    fig.add_trace(
        go.Scatter(
            x=[300, 500000],
            y=[300, 500000],
            mode="lines",
            line=dict(color="#f97316", dash="dash"),
            name="Aniq moslik",
        ),
        1,
        1,
    )
    fig.update_xaxes(type="log", title_text="E’lon narxi", row=1, col=1)
    fig.update_yaxes(type="log", title_text="Prognoz", row=1, col=1)
    errors = 100 * (predictions.predicted_usd / predictions[TARGET] - 1)
    fig.add_trace(
        go.Histogram(
            x=errors[errors.abs() <= 100],
            xbins=dict(start=-100, end=100, size=4),
            name="Nisbiy xato",
            marker_color=blue,
        ),
        1,
        2,
    )
    for k, name, color in [
        ("train", "Trening", blue),
        ("validation", "Validatsiya", "#0d9488"),
    ]:
        y = stats["curve"][k]
        fig.add_trace(
            go.Scatter(x=list(range(5, 101, 5)), y=y, name=name, line_color=color),
            2,
            1,
        )
    fig.update_xaxes(title_text="Daraxtlarning ulushi (%)", row=2, col=1)
    fig.add_trace(
        go.Bar(
            x=list(stats["segments"]),
            y=[s["mae"] for s in stats["segments"].values()],
            name="MAE",
            marker_color=blue,
        ),
        2,
        2,
    )
    fig.update_layout(
        template="plotly_white",
        height=900,
        legend_orientation="h",
        margin=dict(t=135, b=90),
        title=f"AvtoBaho · {t['n']:,} ta test e’loni<br><sup>MAE ${t['mae']:,.0f}  ·  RMSE ${t['rmse']:,.0f}  ·  R² {t['r2']:.3f}  ·  Median mutlaq xato ${t['median']:,.0f}  ·  MAPE {t['mape']:.1f}%</sup>",
    )
    fig.write_html(
        ART / "report.html", include_plotlyjs=True, config={"displaylogo": False}
    )


def main():
    DATA.mkdir(exist_ok=True)
    ART.mkdir(exist_ok=True)
    src = ROOT / "olx_clean.csv"
    df, audit = clean(pd.read_csv(src, dtype={c: "string" for c in CAT}))
    audit["sha256"] = sha256(src.read_bytes()).hexdigest()
    train, test, validation = split(df)
    tune, cal = split(validation, (0.5, 0.5), seed=SEED + 1)
    print(audit, [len(x) for x in [train, test, validation, tune, cal]], flush=True)
    for name, part in [
        ("cleaned", df),
        ("train", train),
        ("test", test),
        ("validation", validation),
    ]:
        part.to_csv(DATA / f"{name}.csv", index=False)
    config = {
        "categories": {
            c: sorted(train[c].unique().tolist()) for c in CAT if c != "model"
        },
        "encoder": fit_encoder(train),
    }
    model, stats = train_models(train, tune, config)
    config["calibration"] = calibrate(
        cal[TARGET].to_numpy(), predict(model, config, cal)
    )
    for spec, replicas in zip(config["specs"], model, strict=True):
        for filename, booster in zip(spec["files"], replicas, strict=True):
            booster.save_model(ART / filename)
    dump("config.json", config)
    stats.update(
        audit=audit,
        split={"train": len(train), "validation": len(validation), "test": len(test)},
        tune_size=len(tune),
        calibration_size=len(cal),
        validation=scores(validation[TARGET], predict(model, config, validation)),
    )
    # All model and calibration decisions are frozen before the first test prediction.
    pred = predict(model, config, test)
    y = test[TARGET].to_numpy()
    lo, hi = interval(pred, config["calibration"])
    stats["test"] = scores(y, pred)
    named = ((test.brand != "Other") & (test.model != "Other")).to_numpy(dtype=bool)
    stats["named"] = scores(y[named], pred[named])
    stats["unnamed"] = scores(y[~named], pred[~named])
    stats["unnamed_sse_pct"] = float(
        100 * np.sum((y[~named] - pred[~named]) ** 2) / np.sum((y - pred) ** 2)
    )
    stats["previous"] = json.loads((ROOT / "previous_metrics.json").read_text())
    stats["coverage"] = float(100 * np.mean((lo <= y) & (y <= hi)))
    base = train.groupby(["brand", "model", "year"])[TARGET].median()
    typical = train.groupby(["brand", "model"])[TARGET].median()
    baseline = test.join(base.rename("b"), on=["brand", "model", "year"]).join(
        typical.rename("m"), on=["brand", "model"]
    )
    stats["baseline"] = scores(
        y, baseline.b.fillna(baseline.m).fillna(train[TARGET].median()).to_numpy()
    )
    stats["segments"] = {}
    for label, mask in [
        ("< $5k", y < 5000),
        ("$5–15k", (y >= 5000) & (y < 15000)),
        ("$15–30k", (y >= 15000) & (y < 30000)),
        ("$30–60k", (y >= 30000) & (y < 60000)),
        ("≥ $60k", y >= 60000),
    ]:
        stats["segments"][label] = scores(y[mask], pred[mask])
    detail = test.assign(
        predicted_usd=pred, lower_usd=lo, upper_usd=hi, absolute_error=np.abs(y - pred)
    )
    detail.to_csv(ART / "test_predictions.csv", index=False, float_format="%.2f")
    dump("metrics.json", stats)
    print({k: stats[k] for k in ["test", "coverage", "baseline", "segments"]})
    offline_report(stats, detail)
    from train_fleet import main as refresh_fleet
    from train_market import main as refresh_market

    refresh_market()
    refresh_fleet()


if __name__ == "__main__":
    main()

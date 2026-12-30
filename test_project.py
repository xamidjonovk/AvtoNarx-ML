"""Run with .venv/bin/python -m unittest -v."""

import unittest
from hashlib import sha256

import numpy as np
import pandas as pd
from fastapi import HTTPException
from pydantic import ValidationError

from backend.features import (
    ART,
    CAT,
    DATA,
    FEATURES,
    ROOT,
    TARGET,
    clean,
    cross_fit,
    groups,
    predict,
)
from backend.main import Vehicle, cfg, estimate, metrics, model
from train import scores


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts = [
            pd.read_csv(DATA / f"{n}.csv", dtype={c: "string" for c in CAT})
            for n in ("train", "test", "validation")
        ]

    def test_original_and_cleaning(self):
        file = ROOT / "olx_clean.csv"
        self.assertEqual(
            sha256(file.read_bytes()).hexdigest(), metrics["audit"]["sha256"]
        )
        raw = pd.read_csv(file, dtype={c: "string" for c in CAT})
        df, audit = clean(raw)
        self.assertEqual(audit["retained"], sum(map(len, self.parts)))
        self.assertTrue(df.loc[df.fuel_type.eq("Electric"), "engine_l"].eq(0).all())
        self.assertFalse(((df.fuel_type != "Electric") & (df.engine_l == 0)).any())
        self.assertFalse(df.duplicated().any())
        self.assertTrue(df.price_usd.gt(0).all())

    def test_split_and_profile_isolation(self):
        self.assertEqual([len(p) for p in self.parts], [43949, 12557, 6278])
        ids = [set(groups(p)) for p in self.parts]
        self.assertEqual(sum(map(len, ids)), len(set.union(*ids)))

    def test_own_price_is_excluded(self):
        part = self.parts[0].iloc[:1500].copy()
        before = cross_fit(part)
        part.loc[0, TARGET] *= 10
        after = cross_fit(part)
        pd.testing.assert_series_equal(before.iloc[0], after.iloc[0])

    def test_model_round_trip(self):
        test = self.parts[1]
        prices = predict(model, cfg, test[FEATURES])
        results = pd.read_csv(ART / "test_predictions.csv")
        np.testing.assert_allclose(prices, results.predicted_usd, atol=0.0051)
        self.assertAlmostEqual(
            scores(test[TARGET], prices)["mae"], metrics["test"]["mae"], places=3
        )
        self.assertTrue(
            (results.lower_usd < prices).all() and (results.upper_usd > prices).all()
        )

    def test_manual_entry_and_inference(self):
        from unittest.mock import patch

        from backend import main

        row = self.parts[0].query("model=='Malibu'").dropna().iloc[0]
        car = row[FEATURES].to_dict()
        with patch.object(main, "predict", wraps=main.predict) as fn:
            known = estimate(
                Vehicle(
                    **dict(car, brand="  chevrolet ", model="malibu", allow_unseen=True)
                )
            )
            new = estimate(
                Vehicle(
                    **dict(car, brand="NewBrand", model="NewName", allow_unseen=True)
                )
            )
            self.assertEqual(fn.call_count, 2)
        self.assertTrue(known["known"])
        self.assertFalse(new["known"])
        self.assertTrue(new["price"] > 0 and new["notes"] and new["low"] is None)
        self.assertEqual(new["n"], 0)
        self.assertEqual(new["method"], "XGBoost")

    def test_market_split(self):
        from backend.main import market
        from train_market import PROFILE, keys, partition

        _, rows, stats = market
        self.assertTrue(rows.olx_id.is_unique)
        self.assertFalse(rows.duplicated(PROFILE + [TARGET]).any())
        historical = pd.concat(self.parts)
        dev, test = partition(rows, historical)
        self.assertLess(dev.listed.max(), test.listed.min())
        self.assertFalse(keys(dev, PROFILE).isin(keys(test, PROFILE)).any())
        for extra in [[TARGET], ["color", "transmission", "region"]]:
            cols = PROFILE + extra
            self.assertFalse(keys(test, cols).isin(keys(historical, cols)).any())
        self.assertEqual(len(test), stats["updated"]["n"])
        self.assertLess(stats["updated"]["mae"], stats["baseline"]["mae"])

    def test_local_market_and_fallback(self):
        car = {
            "brand": "Chevrolet",
            "model": "Malibu",
            "year": 2022,
            "mileage_km": 45000,
            "fuel_type": "Petrol",
            "engine_l": 2,
            "transmission": "Automatic",
            "body_type": "Sedan",
            "color": "White",
            "condition": "Excellent",
            "region": "Tashkent",
            "owners": 1,
        }
        result = estimate(Vehicle(**car))
        self.assertEqual(result["market"]["count"], 12)
        self.assertEqual(result["market"]["median"], 25150)
        self.assertTrue(result["low"] < result["price"] < result["high"])
        self.assertEqual(result["price"], 26018)
        self.assertEqual(sum(x["n"] for x in result["years"]), result["n"])
        for changes in (
            {"region": "Bukhara"},
            {"engine_l": 3.5},
            {"condition": "Needs repair"},
            {"mileage_km": 950000},
        ):
            other = car | changes
            fallback = estimate(Vehicle(**other))
            self.assertNotIn("market", fallback)
            self.assertEqual(
                fallback["price"], round(predict(model, cfg, pd.DataFrame([other]))[0])
            )

    def test_fleet_holdout(self):
        from backend.main import fleet, market
        from train_fleet import PROFILE, keys, split_fleet

        _, rows, stats = fleet
        self.assertTrue(rows.olx_id.is_unique)
        self.assertFalse(rows.duplicated(PROFILE + [TARGET]).any())
        self.assertTrue(
            set(stats["weights"]).isdisjoint(
                {"Chevrolet|" + k for k in market[2]["weights"]}
            )
        )
        historical = pd.concat(self.parts)
        dev, test = split_fleet(rows, historical)
        self.assertEqual(len(test), stats["updated"]["n"])
        self.assertFalse(keys(dev, PROFILE).isin(keys(test, PROFILE)).any())
        for cols in [PROFILE + [TARGET], PROFILE + ["color", "transmission", "region"]]:
            self.assertFalse(keys(test, cols).isin(keys(historical, cols)).any())
        for key, part in test.groupby(["brand", "model"]):
            before = dev[(dev.brand == key[0]) & (dev.model == key[1])]
            if len(before):
                self.assertLess(before.listed.max(), part.listed.min())
        for name in stats["weights"]:
            result = stats["holdout"][name]
            self.assertGreaterEqual(result["active"], 3)
            for metric in ["mape", "mae"]:
                self.assertLess(result["updated"][metric], result["baseline"][metric])

    def test_fleet_inference(self):
        from backend.main import fleet, options

        _, rows, stats = fleet
        self.assertEqual(
            options()["configurations"]["BYD|Yuan Up"]["2025"]["engine_l"], 0
        )
        for name in stats["weights"]:
            brand, model_name = name.split("|")
            part = rows[(rows.brand == brand) & (rows.model == model_name)]
            with self.subTest(name=name):
                for _, row in part.dropna().iterrows():
                    car = row[FEATURES].to_dict()
                    result = estimate(Vehicle(**car))
                    if "market" in result:
                        break
                self.assertIn("market", result)
                self.assertEqual(result["n"], len(part))
                self.assertTrue(result["low"] < result["price"] < result["high"])
                self.assertNotIn(
                    "market", estimate(Vehicle(**(car | {"region": "Bukhara"})))
                )
        self.assertNotIn(
            "market", estimate(Vehicle(**(car | {"brand": "Daewoo", "model": "Nexia"})))
        )

    def test_no_cross_brand_or_fuel_matches(self):
        from backend.fleet import neighbors
        from backend.main import fleet

        pool = fleet[1].query("model=='Yuan Up'")
        row = next(pool.itertuples())
        self.assertIsNone(neighbors(row, pool.assign(brand="Kia")))
        self.assertIsNone(neighbors(row, pool.assign(fuel_type="Hybrid")))
        self.assertIsNone(neighbors(row, pool.assign(year=row.year - 1)))

    def test_diagnostics(self):
        self.assertEqual(
            metrics["named"]["n"] + metrics["unnamed"]["n"], metrics["test"]["n"]
        )
        self.assertEqual(sum(map(len, model)), 9)

    def test_web_examples(self):
        tr = self.parts[0]
        for fuel in ("Electric", "Petrol", "Gas-Petrol", "Hybrid", "Diesel"):
            row = tr[tr.fuel_type.eq(fuel)].dropna().iloc[0]
            payload = row[FEATURES].to_dict()
            response = estimate(Vehicle(**payload))
            self.assertTrue(0 < response["low"] < response["price"] < response["high"])
            self.assertEqual(sum(x["n"] for x in response["years"]), response["n"])
        with self.assertRaises(ValidationError):
            Vehicle(**dict(payload, mileage_km=-5))
        with self.assertRaises(HTTPException):
            estimate(Vehicle(**dict(payload, model="INVALID")))
        with self.assertRaises(HTTPException):
            estimate(Vehicle(**dict(payload, fuel_type="Electric", engine_l=2)))


if __name__ == "__main__":
    unittest.main()

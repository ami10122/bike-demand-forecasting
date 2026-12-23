#!/usr/bin/env python3
"""
One-at-a-time hyperparameter sweep for my_team XGBoost model.

For each experiment only ONE parameter changes from the default;
all others stay fixed.  Results are saved to experiment_grid_results.csv.
"""

import importlib.util
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

# ── paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent
TEAM_DIR    = ROOT / "submissions" / "my_team"
DATASET_DIR = ROOT / "dataset"

TRAIN_CSV       = DATASET_DIR / "local_train_set.csv"
PUBLIC_VAL_CSV  = DATASET_DIR / "public_val_targets.csv"
PRIVATE_VAL_CSV = DATASET_DIR / "private_val_labels.csv"
OUTPUT_CSV      = ROOT / "experiment_grid_results.csv"

# ── load model helper (engineer_features) ─────────────────────────────────
sys.path.insert(0, str(TEAM_DIR))
spec = importlib.util.spec_from_file_location("model", TEAM_DIR / "model.py")
model_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_mod)
BikeDemandModel = model_mod.BikeDemandModel

# ── features ───────────────────────────────────────────────────────────────
FEATURES_TO_USE = [
    "start_lat", "start_lng", "distance_to_city_center",
    "distance_to_nearest_rail_station",
    "temperature_2m", "apparent_temperature", "precipitation",
    "snowfall", "cloud_cover",
    "weekend", "working_day", "holiday",
    "total_poi_density", "green_infra_score",
    "weather_temp_humidity_ratio", "weather_bad_index",
    "profile_commercial_vs_leisure", "profile_transit_hub_score",
    "profile_university_density",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
]

# ── default params ─────────────────────────────────────────────────────────
DEFAULT = dict(
    n_estimators  = 500,
    max_depth     = 6,
    learning_rate = 0.05,
    subsample     = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 5,
    objective     = "reg:absoluteerror",
    n_jobs        = -1,
    random_state  = 42,
    verbosity     = 0,
)

# ── experiments: (label, overrides) ────────────────────────────────────────
EXPERIMENTS = [
    ("default (lr=0.05, depth=6, n=500)", {}),
    ("lr=0.03, depth=8, n=800",           {"learning_rate": 0.03, "max_depth": 8, "n_estimators": 800}),
]


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.array(y_true) - np.clip(np.array(y_pred), 0, None))))


def run():
    print("Loading training data …")
    train_raw = pd.read_csv(TRAIN_CSV, low_memory=False)
    train_eng = BikeDemandModel.engineer_features(train_raw)
    X_train   = train_eng[FEATURES_TO_USE]
    y_train   = train_raw["demand"]
    print(f"  {len(X_train):,} rows (full), {len(FEATURES_TO_USE)} features\n")

    print("Loading validation data …")
    pub_val  = pd.read_csv(PUBLIC_VAL_CSV,  low_memory=False)
    priv_val = pd.read_csv(PRIVATE_VAL_CSV, low_memory=False)
    val_eng  = BikeDemandModel.engineer_features(pub_val)
    X_val    = val_eng[FEATURES_TO_USE]
    y_val    = priv_val.set_index("id").loc[pub_val["id"], "demand"].values
    city_val = (
        priv_val.set_index("id").loc[pub_val["id"], "city"].values
        if "city" in priv_val.columns else None
    )
    print(f"  {len(X_val):,} rows\n")

    results = []
    for label, overrides in EXPERIMENTS:
        params = {**DEFAULT, **overrides}
        changed = list(overrides.keys())[0] if overrides else "none"
        print(f"[{label}]")
        t0 = time.time()
        xgb = XGBRegressor(**params)
        xgb.fit(X_train, y_train)
        elapsed = time.time() - t0

        preds = xgb.predict(X_val)
        overall = mae(y_val, preds)

        row = {
            "experiment":    label,
            "changed_param": changed,
            "n_estimators":  params["n_estimators"],
            "max_depth":     params["max_depth"],
            "learning_rate": params["learning_rate"],
            "mae_overall":   round(overall, 6),
            "train_sec":     round(elapsed, 1),
        }

        if city_val is not None:
            for city in sorted(set(city_val)):
                mask = city_val == city
                row[f"mae_{city.replace(' ', '_')}"] = round(mae(y_val[mask], preds[mask]), 6)

        results.append(row)
        print(f"  MAE overall={overall:.6f}  ({elapsed:.0f}s)\n")

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved: {OUTPUT_CSV}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run()

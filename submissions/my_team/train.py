#!/usr/bin/env python3
"""
Training script for the bike-demand submission.

Run from this folder:

    cd submissions/YOUR_TEAM_NAME
    python train.py

Expected dataset:

    ../../dataset/train_set.csv

Output:

    weights.joblib

The evaluator will later load weights.joblib through predict.py.
"""

from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBRegressor

from model import BikeDemandModel


DATA_ROOT = Path("../../dataset")

# Switch between these depending on what you're doing:
#   local_train_set_half1.csv  — fast dev (~640K rows, ~2x faster to train)
#   local_train_set.csv        — full local train split (80% of city1+city2)  ← active
#   train_set.csv              — full original dataset (use for final submission)
TRAIN_CSV = DATA_ROOT / "local_train_set.csv"

OUTPUT_WEIGHTS = "weights.joblib"

# ---------------------------------------------------------------------------
# XGBoost hyperparameters
#
# n_estimators   : number of trees — more trees = better fit, but slower.
# max_depth      : how deep each tree grows — deeper = captures more patterns,
#                  but risks overfitting. 6 is a safe default.
# learning_rate  : how much each new tree corrects the previous ones — lower
#                  is more robust but needs more trees.
# subsample      : fraction of training rows used per tree — adds randomness,
#                  reduces overfitting.
# colsample_bytree: fraction of features sampled per tree — same idea.
# min_child_weight: minimum number of demand samples in a leaf — prevents the
#                  model from learning from tiny, noisy groups.
# objective      : reg:squarederror — standard regression (minimise MSE).
# ---------------------------------------------------------------------------
XGB_PARAMS = dict(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    objective="reg:absoluteerror",
    n_jobs=-1,
    random_state=42,
    verbosity=1,
)

FEATURES_TO_USE = [
    # 1. Base Raw Geospatial Columns
    "start_lat",
    "start_lng",
    "distance_to_city_center",
    "distance_to_nearest_rail_station",

    # 2. Base Raw Weather Columns
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "snowfall",
    "cloud_cover",

    # 3. Base Raw Calendar Signals
    "weekend",
    "working_day",
    "holiday",

    # 4. Engineered Density Aggregations & Interactions
    "total_poi_density",
    "green_infra_score",
    "weather_temp_humidity_ratio",
    "weather_bad_index",

    # 5. Engineered Location Archetype Profiles
    "profile_commercial_vs_leisure",
    "profile_transit_hub_score",
    "profile_university_density",

    # 6. Engineered Cyclical Temporal Markers
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]


def main() -> None:
    print("Loading training data...")
    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    print(f"  {len(train):,} station-hour rows loaded")

    print("Engineering features...")
    train_engineered = BikeDemandModel.engineer_features(train)

    X_train = train_engineered[FEATURES_TO_USE]
    y_train = train["demand"]

    print(f"Training XGBoost on {len(X_train):,} rows, {len(FEATURES_TO_USE)} features...")
    xgb_model = XGBRegressor(**XGB_PARAMS)
    xgb_model.fit(X_train, y_train)
    print("Training complete.")

    artifacts = {
        "model": xgb_model,
        "feature_columns": FEATURES_TO_USE,
    }

    joblib.dump(artifacts, OUTPUT_WEIGHTS)
    print(f"Saved {OUTPUT_WEIGHTS}")


if __name__ == "__main__":
    main()
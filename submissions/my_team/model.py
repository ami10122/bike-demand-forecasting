import numpy as np
import pandas as pd

#from build_station_hour_eval_data import STATION_METADATA_COLUMNS


class BikeDemandModel:
    """
    Put your actual model logic here.

    This file should contain:
        - feature creation used during prediction
        - model-specific preprocessing
        - prediction logic

    Do NOT load weights.joblib here.
    The weights are loaded in predict.py and passed into this class.
    """

    def __init__(self):
        self.artifacts = None

    def load_artifacts(self, artifacts: dict) -> None:
        """
        Store all objects created by train.py.

        Examples:
            artifacts["model"]
            artifacts["feature_columns"]
            artifacts["scaler"]
        """
        self.artifacts = artifacts

    @staticmethod
    def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 1 of the preprocessing pipeline — runs before engineer_features.

        Does two things:
          1. Null handling: fills missing values with sensible defaults instead of
             letting NaNs propagate silently into XGBoost trees or computed features.
          2. Type normalisation: ensures every column the model touches is a proper
             float/int so pandas/numpy operations behave consistently.

        Per-column fill strategy:
          - Binary flags (weekend, holiday, working_day): 0  — assume the common case.
          - Calendar ints (hour, weekday): 0  — safe fallback; cyclical transform turns
            it into a valid coordinate anyway.
          - Distances (meters): column median when available, else 5 000 m — better than
            0 which would be "at the city centre", a misleading value.
          - Weather columns: physically neutral defaults (mild dry day).
          - POI / infrastructure counts: 0  — station has no recorded infrastructure.
          - Coordinates (lat/lng): global column median — avoids (0, 0) which is the
            Gulf of Guinea, far from any city in the dataset.
        """
        X = df.copy()

        # ------------------------------------------------------------------ #
        # Binary / calendar integer columns
        # ------------------------------------------------------------------ #
        int_zero_cols = ["weekend", "holiday", "working_day", "hour", "weekday"]
        for col in int_zero_cols:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0).astype(int)
            else:
                X[col] = 0

        # ------------------------------------------------------------------ #
        # Distance columns — fill with median or 5000 m fallback
        # ------------------------------------------------------------------ #
        distance_cols = [
            "distance_to_city_center",
            "distance_to_nearest_rail_station",
        ]
        for col in distance_cols:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce")
                median_val = X[col].median()
                fill_val = median_val if pd.notna(median_val) else 5000.0
                X[col] = X[col].fillna(fill_val).clip(lower=0.0)
            else:
                X[col] = 5000.0

        # ------------------------------------------------------------------ #
        # Weather columns — create column with default if entirely absent
        # ------------------------------------------------------------------ #
        weather_defaults = {
            "temperature_2m":       15.0,   # °C, pleasant spring day
            "apparent_temperature": 15.0,
            "relative_humidity_2m": 60.0,   # % — comfortable
            "precipitation":         0.0,
            "rain":                  0.0,
            "snowfall":              0.0,
            "cloud_cover":          30.0,   # % — mostly clear
            "wind_speed_10m":        5.0,   # m/s — light breeze
        }
        for col, default in weather_defaults.items():
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce").fillna(default)
            else:
                X[col] = default

        # ------------------------------------------------------------------ #
        # POI / infrastructure counts — 0 = no recorded infrastructure nearby
        # ------------------------------------------------------------------ #
        poi_infra_cols = [
            "university_count_1000m",
            "office_poi_count_1000m",
            "retail_poi_count_1000m",
            "restaurant_cafe_count_500m",
            "transit_stop_count_500m",
            "bike_lane_length_500m",
            "park_area_500m",
        ]
        for col in poi_infra_cols:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0).clip(lower=0.0)
            else:
                X[col] = 0.0

        # ------------------------------------------------------------------ #
        # Geospatial coordinates — fill with column median (avoids (0, 0))
        # ------------------------------------------------------------------ #
        for col in ["start_lat", "start_lng"]:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce")
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val if pd.notna(median_val) else 0.0)
            else:
                X[col] = 0.0

        return X

    @staticmethod
    def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Builds features used in training and inference.
        Calls prepare_features first to handle nulls and type issues.
        """
        X = BikeDemandModel.prepare_features(df)



        # Cyclical Time Transformations (Using 'hour' and 'weekday')
        # Converts cyclical loops into continuous coordinates so 23:00 is close to 00:00

        if "target_hour_start" in X.columns:
            X["target_hour_start"] = pd.to_datetime(X["target_hour_start"])
            X["hour"] = X["target_hour_start"].dt.hour

        if "hour" in X.columns:
            X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24.0)
            X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24.0)
        else:
            X["hour_sin"] = 0.0
            X["hour_cos"] = 0.0

        if "weekday" in X.columns:
            X["weekday_sin"] = np.sin(2 * np.pi * X["weekday"] / 7.0)
            X["weekday_cos"] = np.cos(2 * np.pi * X["weekday"] / 7.0)
        else:
            X["weekday_sin"] = 0.0
            X["weekday_cos"] = 0.0

        # Infrastructure & POI Density
        # Groups location metrics to help the model score entirely unseen stations/cities
        poi_cols = [
            "university_count_1000m",
            "office_poi_count_1000m",
            "retail_poi_count_1000m",
            "restaurant_cafe_count_500m",
            "transit_stop_count_500m"
        ]
        available_pois = [c for c in poi_cols if c in X.columns]
        X["total_poi_density"] = X[available_pois].sum(axis=1) if available_pois else 0.0

        # Interaction between infrastructure assets
        if "bike_lane_length_500m" in X.columns and "park_area_500m" in X.columns:
            X["green_infra_score"] = X["bike_lane_length_500m"] * np.log1p(X["park_area_500m"])
        else:
            X["green_infra_score"] = 0.0


        # Station Profiles
        park_log = np.log1p(X.get("park_area_500m", 0.0))
        offices = X.get("office_poi_count_1000m", 0.0)
        leisure = X.get("restaurant_cafe_count_500m", 0.0) + X.get("retail_poi_count_1000m", 0.0)

        # Profile: Commercial vs Leisure Balance
        # High value = Corporate Commuter Haven | Low value = Social/Leisure Hub
        X["profile_commercial_vs_leisure"] = (offices + 1.0) / (leisure + park_log + 1.0)

        # Profile: Commuter Transit Connectivity Hub
        transit = X.get("transit_stop_count_500m", 0.0)
        bike_lanes = np.log1p(X.get("bike_lane_length_500m", 0.0))
        dist_rail = X.get("distance_to_nearest_rail_station", 1000.0)
        # Closer rail stations diminish the denominator, boosting the hub score
        X["profile_transit_hub_score"] = (transit * bike_lanes) / np.log1p(dist_rail + 1.0)

        # Profile: University Isolation vs Center Core
        X["profile_university_density"] = X.get("university_count_1000m", 0.0) / np.log1p(
            X.get("distance_to_city_center", 1.0) + 1.0)

        # Weather Stress Context
        if "temperature_2m" in X.columns and "relative_humidity_2m" in X.columns:
            X["weather_temp_humidity_ratio"] = X["temperature_2m"] * (X["relative_humidity_2m"] / 100.0)
        else:
            X["weather_temp_humidity_ratio"] = 0.0

        if "rain" in X.columns and "wind_speed_10m" in X.columns:
            X["weather_bad_index"] = X["rain"] * X["wind_speed_10m"]
        else:
            X["weather_bad_index"] = 0.0

        # Take log of potentially huge numbers
        columns_to_log = [
            "distance_to_city_center",
            "distance_to_nearest_rail_station",
            "total_poi_density",
            "green_infra_score",
            "profile_transit_hub_score",
            "weather_bad_index"
        ]

        for col in columns_to_log:
            if col in X.columns:
                X[col] = np.log1p(X[col])

        return X

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        """
        Predict bike demand for each row in test_df.

        Parameters
        ----------
        test_df:
            Hidden station-hour test features provided by the evaluator.
            It does NOT contain the demand column.

        Returns
        -------
        np.ndarray:
            One numeric prediction per row in test_df.
        """
        if self.artifacts is None:
            raise RuntimeError("Model is not loaded. Call load_artifacts() first.")

        X_features = self.engineer_features(test_df)
        feature_columns = self.artifacts["feature_columns"]
        xgb_model = self.artifacts["model"]

        preds = xgb_model.predict(X_features[feature_columns])

        return np.maximum(0.0, preds)
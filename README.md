# Bike Demand Forecasting - IML Hackathon 2026

A team project of four, built during the hackathon of the Introduction to Machine Learning course (67577) at the Hebrew University of Jerusalem. This is my personal copy of the project; the team is credited below.

## The challenge

A bike-sharing company runs stations in several cities. The task: predict **how many rides will start from a given station in a given hour**.

- The model is trained on ride history from two main cities.
- It must also generalize to a third city with only a small amount of history, and is tested on a fourth city it never saw.
- Predictions are scored by mean absolute error (MAE) on hidden test data.

## Our approach

Our model is in [`submissions/my_team/`](submissions/my_team/). It is an **XGBoost regressor** trained to minimise absolute error.

1. **Data preparation.** Ride-level data is aggregated into one row per station and hour, including hours with zero rides. Missing values are filled with sensible defaults per column type, so no NaNs reach the model.
2. **Feature engineering.**
   - Cyclical time features: hour of day and day of week encoded as sine and cosine, so 23:00 sits next to 00:00.
   - Weather: temperature, humidity, rain and wind, plus combined indicators such as a bad-weather index.
   - Station profiles built from the surroundings instead of station IDs: commercial vs. leisure balance, transit-hub score, nearby points of interest, bike lanes and parks. This lets the model score stations and cities it has never seen.
3. **Training and tuning.** The data is split into training and validation sets, and a one-parameter-at-a-time hyperparameter sweep (`experiment_grid.py`) compares settings on the validation sets.
4. **Evaluation.** The model is scored on held-out validation data by MAE per city.

## Repository structure

| Path | What it is |
|---|---|
| `submissions/my_team/` | Our solution: `model.py` (features and model), `train.py`, `predict.py`, trained `weights.joblib` |
| `experiment_grid.py` | Our hyperparameter sweep for the XGBoost model |
| `split_dataset.py` | Splits the raw data into training, validation and test sets |
| `submissions/dummy_*` | Simple baselines for comparison (provided by the course) |
| `base_model.py`, `build_station_hour_eval_data.py`, `evaluate.py`, `check_submission_format.py` | Course-provided framework: submission interface, data conversion, MAE evaluator and format checker |

## How to run

The dataset is not included in the repository. Place `train_set.csv` in a `dataset/` folder at the root, then:

```
pip install pandas numpy scikit-learn xgboost joblib

python split_dataset.py            # build training and validation splits
cd submissions/my_team
python train.py                    # train the model, writes weights.joblib
cd ../..
python evaluate.py                 # MAE per city on the validation data
```

## Team

Aminadav Eliyahu, Yael Malach, Avraham Grenader, Ohad Goldberg

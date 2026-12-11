"""Freight rate model: time-based validation, final fit, validation + December predictions.

Run:  python train.py
Writes: validation_predictions.csv, data/december_chart_inputs.csv (filled),
        outputs/cv_metrics.csv
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
DATA = ROOT / "data"
EPOCH = pd.Timestamp("2025-01-01")
EQUIP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
# Three configs averaged in log space (small, robust ensemble)
CONFIGS = [dict(max_leaf_nodes=15), dict(max_leaf_nodes=31), dict(max_leaf_nodes=63)]


def load():
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    val = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    dec = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    return train, val, dec


def build_city_table(train, val):
    """City -> lat/lon from the data (December inputs only carry city names)."""
    rows = []
    for df in (train, val):
        for side in ("pickup", "delivery"):
            rows.append(df[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(rows).drop_duplicates("city").set_index("city")


def features(df, cities, coords):
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"].astype(float)
    X["log_distance"] = np.log(X["distance"])
    # negative weights are sign errors (|w| matches the valid range); NaN left for the model
    X["weight"] = df["weight"].abs()
    X["equipment"] = df["equipment"].map(EQUIP)
    X["pickup"] = pd.Categorical(df["pickup"], categories=cities)
    X["delivery"] = pd.Categorical(df["delivery"], categories=cities)
    X["pickup_lat"] = df["pickup"].map(coords["lat"])
    X["pickup_lon"] = df["pickup"].map(coords["lon"])
    X["delivery_lat"] = df["delivery"].map(coords["lat"])
    X["delivery_lon"] = df["delivery"].map(coords["lon"])
    X["dow"] = df["date"].dt.dayofweek
    # days since start; beyond the last training day trees hold the latest observed level
    X["t"] = (df["date"] - EPOCH).dt.days
    return X


def fit(X, y):
    models = []
    for cfg in CONFIGS:
        m = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=500, l2_regularization=1.0,
            categorical_features="from_dtype", random_state=0, **cfg,
        )
        models.append(m.fit(X, y))
    return models


def predict(models, X):
    return np.exp(np.mean([m.predict(X) for m in models], axis=0))  # back to dollars


def metrics(actual, pred):
    err = np.abs(actual - pred)
    return dict(MAE=err.mean(), MAPE_pct=(err / actual).mean() * 100,
                MedAPE_pct=(err / actual).median() * 100 if hasattr(err / actual, "median") else np.median(err / actual) * 100,
                RMSE=np.sqrt(((actual - pred) ** 2).mean()))


def main():
    train, val, dec = load()
    coords = build_city_table(train, val)
    cities = sorted(coords.index)
    X = features(train, cities, coords)
    y = np.log(train["posted_rate"])

    # Time-based validation: always train on the past, test on the next month (mimics Nov/Dec forecasting)
    rows = []
    for start, end in [("2025-07-01", "2025-08-01"), ("2025-08-01", "2025-09-01"),
                       ("2025-09-01", "2025-10-01"), ("2025-10-01", "2025-11-01")]:
        tr, te = train["date"] < start, (train["date"] >= start) & (train["date"] < end)
        pred = predict(fit(X[tr], y[tr]), X[te])
        actual = train.loc[te, "posted_rate"].to_numpy()
        err = np.abs(actual - pred)
        rows.append(dict(test_month=start[:7], n=int(te.sum()), MAE=err.mean(),
                         MAPE_pct=(err / actual).mean() * 100, MedAPE_pct=np.median(err / actual) * 100,
                         RMSE=np.sqrt(((actual - pred) ** 2).mean())))
    cv = pd.DataFrame(rows)
    (ROOT / "outputs").mkdir(exist_ok=True)
    cv.round(2).to_csv(ROOT / "outputs" / "cv_metrics.csv", index=False)
    print(cv.round(2).to_string(index=False))
    print("mean MAE %.1f | mean MAPE %.2f%%" % (cv.MAE.mean(), cv.MAPE_pct.mean()))

    # Final fit on all labelled data
    models = fit(X, y)
    pred_val = predict(models, features(val, cities, coords))
    out = pd.DataFrame({"load_id": val["load_id"], "predicted_rate": pred_val.round(2)})
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    out = template[["load_id"]].merge(out, on="load_id", how="left")  # keep template order
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    # December chart: fixed lane, only the date changes
    Xd = features(dec, cities, coords)
    dec_out = pd.read_csv(DATA / "december_chart_inputs.csv")
    dec_out["predicted_rate"] = predict(models, Xd).round(2)
    dec_out.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print("wrote validation_predictions.csv and December predictions")


if __name__ == "__main__":
    main()

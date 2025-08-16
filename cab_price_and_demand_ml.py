import argparse
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# create all dirs if not presentt
def make_dirs():
    for d in ["models", "reports", "predictions"]:
        os.makedirs(d, exist_ok=True)


# safe datetimeparser
def parse_date(val):
    if pd.isna(val):
        return pd.NaT
    return pd.to_datetime(val, utc=True, errors="coerce")


# distance in km betweentwo lat/long points
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0088
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return R * (2 * np.arcsin(np.sqrt(a)))


# clean raw data+add new features
def preprocess(df, grid_precision=2):
    df["booking_time_dt"] = df["booking_time"].apply(parse_date)
    df["ride_time_dt"] = df["ride_time"].apply(parse_date)
    df["pickup_time"] = df["ride_time_dt"].fillna(df["booking_time_dt"])

    # time-based
    df["pickup_hour"] = df["pickup_time"].dt.hour
    df["pickup_dow"] = df["pickup_time"].dt.dayofweek
    df["pickup_month"] = df["pickup_time"].dt.month
    df["is_weekend"] = df["pickup_dow"].isin([5, 6]).astype(int)

    # spatial
    df["src_lat_grid"] = df["source_lat"].round(grid_precision)
    df["src_lon_grid"] = df["source_long"].round(grid_precision)
    df["dst_lat_grid"] = df["dest_lat"].round(grid_precision)
    df["dst_lon_grid"] = df["dest_long"].round(grid_precision)

    # distance
    df["calc_distance_km"] = haversine(
        df["source_lat"], df["source_long"], df["dest_lat"], df["dest_long"]
    )
    df["trip_distance_km"] = df["distance"].fillna(df["calc_distance_km"])

    # duration
    if "expected_duration" in df.columns:
        dur = pd.to_numeric(df["expected_duration"], errors="coerce")
        if np.nanmedian(dur) > 240:  # if seconds, convert
            dur = dur / 60
        df["expected_duration_min"] = dur
    else:
        df["expected_duration_min"] = np.nan

    # target
    df["target_price"] = df["amount_after_promo"].fillna(df["amount"])

    # filters
    df = df[
        df["source_lat"].between(-90, 90)
        & df["dest_lat"].between(-90, 90)
        & df["source_long"].between(-180, 180)
        & df["dest_long"].between(-180, 180)
    ]
    df = df[df["target_price"].notna() & (df["target_price"] > 0)]
    df = df[df["trip_distance_km"].notna() & (df["trip_distance_km"] >= 0.1)]

    return df


def train_price_model(df):
    num_cols = [
        "trip_distance_km", "expected_duration_min",
        "pickup_hour", "pickup_dow", "pickup_month",
        "src_lat_grid", "src_lon_grid", "dst_lat_grid", "dst_lon_grid",
        "promo_amount"
    ]
    cat_cols = [
        "ride_type", "is_source_airport", "user_gender",
        "device_os", "payment_status", "booking_status", "slot_number"
    ]

    for c in num_cols:
        if c not in df:
            df[c] = np.nan

    X = df[num_cols + cat_cols].copy()
    y = df["target_price"]

    X[num_cols] = X[num_cols].fillna(X[num_cols].median())
    X[cat_cols] = X[cat_cols].fillna("missing")

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    model = Pipeline([
        ("pre", pre),
        ("rf", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(mean_squared_error(y_test, preds, squared=False)),
        "R2": float(r2_score(y_test, preds))
    }
    return model, metrics


def make_demand_data(df, grid_precision=2):
    tmp = df.copy()
    tmp["pickup_hour_bucket"] = tmp["pickup_time"].dt.floor("h")

    group_cols = ["src_lat_grid", "src_lon_grid", "pickup_hour",
                  "pickup_dow", "pickup_month", "is_weekend", "pickup_hour_bucket"]

    demand_df = tmp.groupby(group_cols).size().reset_index(name="demand")
    X = demand_df[["src_lat_grid", "src_lon_grid", "pickup_hour",
                   "pickup_dow", "pickup_month", "is_weekend"]]
    y = demand_df["demand"]
    return X, y, demand_df


def train_demand_model(X, y):
    num_cols = ["src_lat_grid", "src_lon_grid", "pickup_hour",
                "pickup_dow", "pickup_month", "is_weekend"]

    pre = ColumnTransformer([("num", StandardScaler(), num_cols)])
    model = Pipeline([
        ("pre", pre),
        ("rf", RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(mean_squared_error(y_test, preds, squared=False)),
        "R2": float(r2_score(y_test, preds))
    }
    return model, metrics


def main(args):
    make_dirs()
    df = pd.read_csv(args.data)
    df = preprocess(df, grid_precision=args.grid_precision)

    # ---- price model ----
    price_model, price_metrics = train_price_model(df)
    joblib.dump(price_model, "models/price_model.pkl")
    json.dump(price_metrics, open("reports/price_metrics.json", "w"), indent=2)

    # predictions sample
    sample = df.head(200).copy()
    num_cols = ["trip_distance_km", "expected_duration_min",
                "pickup_hour", "pickup_dow", "pickup_month",
                "src_lat_grid", "src_lon_grid", "dst_lat_grid", "dst_lon_grid",
                "promo_amount"]
    cat_cols = ["ride_type", "is_source_airport", "user_gender",
                "device_os", "payment_status", "booking_status", "slot_number"]

    sample[num_cols] = sample[num_cols].fillna(sample[num_cols].median())
    sample[cat_cols] = sample[cat_cols].fillna("missing")
    sample["predicted_price"] = price_model.predict(sample[num_cols + cat_cols])
    sample_out = sample[["pickup_time", "trip_distance_km", "expected_duration_min",
                         "ride_type", "promo_amount", "target_price", "predicted_price"]]
    sample_out.to_csv("predictions/price_predictions_sample.csv", index=False)

    # ---- demand model ----
    X_demand, y_demand, demand_df = make_demand_data(df, args.grid_precision)
    demand_model, demand_metrics = train_demand_model(X_demand, y_demand)
    joblib.dump(demand_model, "models/demand_model.pkl")
    json.dump(demand_metrics, open("reports/demand_metrics.json", "w"), indent=2)

    # demo prediction for top grids + next 6 hrs
    top_grids = demand_df.groupby(["src_lat_grid", "src_lon_grid"])["demand"].sum().reset_index()
    top_grids = top_grids.sort_values("demand", ascending=False).head(50)

    now = pd.Timestamp.utcnow().floor("h")
    future_rows = []
    for _, r in top_grids.iterrows():
        for h in range(6):
            ts = now + pd.Timedelta(hours=h)
            future_rows.append({
                "src_lat_grid": r["src_lat_grid"],
                "src_lon_grid": r["src_lon_grid"],
                "pickup_hour": ts.hour,
                "pickup_dow": ts.dayofweek,
                "pickup_month": ts.month,
                "is_weekend": int(ts.dayofweek in [5, 6])
            })
    demo_X = pd.DataFrame(future_rows)
    demo_X["predicted_demand"] = demand_model.predict(demo_X)
    demo_X.to_csv("predictions/demand_predictions_grid_sample.csv", index=False)

    # report
    print("=== Price Model ===")
    print(json.dumps(price_metrics, indent=2))
    print("\n=== Demand Model ===")
    print(json.dumps(demand_metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="cab_ml_clean.csv")
    parser.add_argument("--grid_precision", type=int, default=2)
    parser.add_argument("--sample_for_train", type=int, default=None)
    args = parser.parse_args()

    main(args)

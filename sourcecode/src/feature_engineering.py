"""
Feature Engineering Module
Creates temporal, weather, and lag features for transit delay prediction.
"""

import pandas as pd
import numpy as np

try:
    import holidays
    US_HOLIDAYS = holidays.US()
except ImportError:
    US_HOLIDAYS = {}


def add_temporal_features(df):
    """Add time-based features derived from the Timestamp column."""
    df = df.copy()
    ts = pd.to_datetime(df["Timestamp"]) if "Timestamp" in df.columns else df.index.to_series()

    df["hour"] = ts.dt.hour
    df["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
    df["day_of_week"] = ts.dt.dayofweek
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    df["is_holiday"] = ts.dt.date.apply(lambda d: 1 if d in US_HOLIDAYS else 0)
    df["is_rush_hour"] = ((ts.dt.hour >= 7) & (ts.dt.hour <= 9) |
                          (ts.dt.hour >= 16) & (ts.dt.hour <= 18)).astype(int)
    df["day_of_month"] = ts.dt.day
    df["week_of_year"] = ts.dt.isocalendar().week.astype(int).values

    # Cyclical encoding for hour and day
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df


def add_weather_features(df, weather_df):
    """
    Merge weather data onto transit data using nearest timestamp.
    One-hot encodes the Weather_Condition column.
    """
    df = df.copy()
    weather = weather_df.copy()
    weather["Timestamp"] = pd.to_datetime(weather["Timestamp"])

    # Ensure df has Timestamp column
    if "Timestamp" not in df.columns and isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp")
    weather = weather.sort_values("Timestamp")

    # Merge on nearest timestamp
    df = pd.merge_asof(df, weather, on="Timestamp", direction="nearest")

    # One-hot encode weather conditions
    if "Weather_Condition" in df.columns:
        dummies = pd.get_dummies(df["Weather_Condition"], prefix="weather")
        df = pd.concat([df, dummies], axis=1)

    return df


def add_lag_features(df, target_col="Delay_Seconds", lags=None):
    """
    Add lag features, rolling mean, and rolling std for the target column.
    Default lags: [1, 2, 3, 6, 12, 24] (at 15-min intervals).
    """
    if lags is None:
        lags = [1, 2, 3, 6, 12, 24]

    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)

    # Rolling statistics
    df["rolling_mean_4"] = df[target_col].rolling(window=4).mean()
    df["rolling_std_4"] = df[target_col].rolling(window=4).std()
    df["rolling_mean_12"] = df[target_col].rolling(window=12).mean()
    df["rolling_std_12"] = df[target_col].rolling(window=12).std()

    # Rate of change
    df["delay_diff"] = df[target_col].diff()

    return df


def build_feature_matrix(df, target_col="Delay_Seconds", drop_cols=None):
    """
    Combine all features into X (features) and y (target).
    Drops NaN rows resulting from lag/rolling features.
    """
    if drop_cols is None:
        drop_cols = ["Timestamp", "RouteID", "StopID", "VehicleID",
                     "Weather_Condition"]

    df = df.copy()

    # Drop non-feature columns
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    features_df = df.drop(columns=cols_to_drop, errors="ignore")

    # Separate target
    y = features_df[target_col]
    X = features_df.drop(columns=[target_col])

    # Drop rows with NaN
    valid_mask = X.notna().all(axis=1) & y.notna()
    X = X[valid_mask]
    y = y[valid_mask]

    return X, y

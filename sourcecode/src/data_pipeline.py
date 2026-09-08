"""
Data Pipeline Module
Handles loading, resampling, imputation, and stationarity checks for transit data.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose


def load_data(path):
    """Load CSV data with parsed timestamps."""
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    return df


def resample_by_route(df, freq="15min"):
    """
    Resample transit data to regular intervals per RouteID-StopID pair.
    Aggregates Delay_Seconds by mean within each time bin.
    """
    df = df.set_index("Timestamp")
    resampled = (
        df.groupby(["RouteID", "StopID"])
        .resample(freq)["Delay_Seconds"]
        .mean()
        .reset_index()
    )
    resampled = resampled.dropna(subset=["Delay_Seconds"])
    return resampled


def impute_missing(df, method="interpolate"):
    """
    Fill missing delay values using interpolation or forward-fill.
    Operates on a single time series (assumes Timestamp index).
    """
    if isinstance(df, pd.Series):
        series = df.copy()
    else:
        series = df["Delay_Seconds"].copy()

    if method == "interpolate":
        series = series.interpolate(method="linear")
    elif method == "ffill":
        series = series.ffill()

    # Fill any remaining NaN at edges
    series = series.bfill().ffill()

    if isinstance(df, pd.DataFrame):
        df = df.copy()
        df["Delay_Seconds"] = series
        return df
    return series


def check_stationarity(series, significance=0.05):
    """
    Perform Augmented Dickey-Fuller test for stationarity.
    Returns dict with test statistic, p-value, and is_stationary flag.
    """
    clean_series = series.dropna()
    if len(clean_series) < 20:
        return {"adf_statistic": None, "p_value": None, "is_stationary": False,
                "message": "Insufficient data for ADF test"}

    result = adfuller(clean_series, autolag="AIC")
    return {
        "adf_statistic": round(result[0], 4),
        "p_value": round(result[1], 6),
        "critical_values": {k: round(v, 4) for k, v in result[4].items()},
        "is_stationary": result[1] < significance,
        "message": "Stationary" if result[1] < significance else "Non-stationary",
    }


def make_stationary(series, max_diff=2):
    """
    Apply differencing until the series passes the ADF test.
    Returns (differenced_series, diff_order).
    """
    diff_order = 0
    current = series.dropna().copy()

    for d in range(max_diff + 1):
        result = check_stationarity(current)
        if result["is_stationary"]:
            return current, diff_order
        if d < max_diff:
            current = current.diff().dropna()
            diff_order += 1

    return current, diff_order


def prepare_route_series(df, route_id, stop_id, freq="15min"):
    """
    Extract a single univariate time series for one route-stop pair.
    Returns a pd.Series indexed by Timestamp.
    """
    mask = (df["RouteID"] == route_id) & (df["StopID"] == stop_id)
    subset = df[mask].copy()
    subset = subset.sort_values("Timestamp")
    subset = subset.set_index("Timestamp")
    series = subset["Delay_Seconds"]
    series = series.resample(freq).mean()
    series = impute_missing(series)
    return series


def decompose_series(series, period=96):
    """
    Decompose time series into trend, seasonal, and residual components.
    Default period=96 (24 hours at 15-min intervals).
    """
    result = seasonal_decompose(series.dropna(), model="additive", period=period)
    return result

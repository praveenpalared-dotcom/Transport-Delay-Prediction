"""
Statistical Models Module
ARIMA/SARIMA and Facebook Prophet implementations for delay forecasting.
"""

import pandas as pd
import numpy as np
import warnings
import pickle
import os

warnings.filterwarnings("ignore")


def fit_arima(train_series, test_series, seasonal=True, m=96, save_path=None):
    """
    Fit Auto-ARIMA model on training data and predict on test data.
    m=96: 96 fifteen-minute intervals per day for daily seasonality.
    Falls back to non-seasonal if seasonal fitting is too slow.
    """
    from pmdarima import auto_arima

    print("Fitting Auto-ARIMA...")

    try:
        # Try seasonal first with a manageable seasonal period
        model = auto_arima(
            train_series,
            seasonal=seasonal,
            m=min(m, 48),  # Cap at 48 to avoid excessive computation
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            max_p=3, max_q=3,
            max_P=2, max_Q=2,
            max_d=2, max_D=1,
            trace=False,
            n_fits=30,
        )
    except Exception:
        # Fallback to non-seasonal
        model = auto_arima(
            train_series,
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            max_p=5, max_q=5,
            trace=False,
        )

    # Forecast
    n_test = len(test_series)
    predictions = model.predict(n_periods=n_test)
    predictions = pd.Series(predictions, index=test_series.index)

    # Metrics
    from src.evaluation import compute_metrics
    metrics = compute_metrics(test_series.values, predictions.values)

    print(f"ARIMA Order: {model.order}")
    if hasattr(model, "seasonal_order"):
        print(f"Seasonal Order: {model.seasonal_order}")
    print(f"ARIMA RMSE: {metrics['RMSE']}, MAE: {metrics['MAE']}")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(model, f)

    return {
        "model": model,
        "predictions": predictions,
        "metrics": metrics,
        "order": model.order,
    }


def fit_prophet(train_df, test_df, save_path=None):
    """
    Fit Facebook Prophet model.
    Expects DataFrames with 'ds' (timestamp) and 'y' (delay) columns.
    """
    from prophet import Prophet

    print("Fitting Prophet...")

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
        changepoint_prior_scale=0.05,
    )

    # Add US holidays
    model.add_country_holidays(country_name="US")

    # Fit on training data
    model.fit(train_df[["ds", "y"]])

    # Predict on test period
    future = test_df[["ds"]].copy()
    forecast = model.predict(future)

    predictions = forecast["yhat"].values
    predictions = pd.Series(predictions, index=test_df.index)

    # Clip negative predictions
    predictions = predictions.clip(lower=0)

    # Metrics
    from src.evaluation import compute_metrics
    metrics = compute_metrics(test_df["y"].values, predictions.values)

    print(f"Prophet RMSE: {metrics['RMSE']}, MAE: {metrics['MAE']}")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(model, f)

    return {
        "model": model,
        "predictions": predictions,
        "metrics": metrics,
        "forecast": forecast,
    }


def prepare_prophet_data(series):
    """Convert a time series to Prophet format (ds, y)."""
    df = pd.DataFrame({
        "ds": series.index,
        "y": series.values,
    })
    return df

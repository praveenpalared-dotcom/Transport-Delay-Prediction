"""
End-to-end pipeline runner.
Generates data, trains all models, produces comparison report and plots.
Run: python scripts/run_pipeline.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")


def main():
    print("=" * 60)
    print("  Transit-AI: Real-Time Delay Prediction Pipeline")
    print("=" * 60)

    # Step 1: Generate data if not exists
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    transit_path = os.path.join(data_dir, "synthetic_transit.csv")
    weather_path = os.path.join(data_dir, "weather_synthetic.csv")

    if not os.path.exists(transit_path) or not os.path.exists(weather_path):
        print("\n[1/6] Generating synthetic data...")
        from src.data_generator import main as generate_data
        generate_data()
    else:
        print("\n[1/6] Synthetic data already exists. Skipping generation.")

    # Step 2: Load and prepare data
    print("\n[2/6] Loading and preparing data...")
    from src.data_pipeline import load_data, resample_by_route, prepare_route_series
    from src.feature_engineering import (add_temporal_features, add_weather_features,
                                         add_lag_features, build_feature_matrix)

    transit_df = load_data(transit_path)
    weather_df = load_data(weather_path)
    resampled = resample_by_route(transit_df, freq="15min")

    ROUTE = "R4"
    STOP = "SR4_5"

    series = prepare_route_series(resampled, route_id=ROUTE, stop_id=STOP, freq="15min")
    print(f"  Series length: {len(series)} data points")

    # Step 3: Train statistical models
    print("\n[3/6] Training statistical models (ARIMA + Prophet)...")
    from src.statistical_models import fit_arima, fit_prophet, prepare_prophet_data

    test_size = 96 * 3
    train_series = series[:-test_size]
    test_series = series[-test_size:]

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outputs_dir = os.path.join(base_dir, "outputs")
    plots_dir = os.path.join(outputs_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    arima_results = fit_arima(train_series, test_series, seasonal=True, m=96,
                              save_path=os.path.join(outputs_dir, "arima_model.pkl"))

    prophet_train = prepare_prophet_data(train_series)
    prophet_test = prepare_prophet_data(test_series)
    prophet_results = fit_prophet(prophet_train, prophet_test,
                                   save_path=os.path.join(outputs_dir, "prophet_model.pkl"))

    # Save statistical predictions
    import pandas as pd
    stat_pred_df = pd.DataFrame({
        "Timestamp": test_series.index,
        "Actual": test_series.values,
        "ARIMA": arima_results["predictions"].values,
        "Prophet": prophet_results["predictions"].values,
    })
    stat_pred_df.to_csv(os.path.join(outputs_dir, "statistical_predictions.csv"), index=False)

    # Step 4: Train deep learning models
    print("\n[4/6] Training deep learning models (LSTM + GRU)...")
    import torch
    from src.deep_learning_model import (TransitLSTM, TransitGRU, prepare_dl_data,
                                          train_model, evaluate_model, save_model, save_scaler)

    mask = (resampled["RouteID"] == ROUTE) & (resampled["StopID"] == STOP)
    route_data = resampled[mask].copy().sort_values("Timestamp")
    route_data = add_temporal_features(route_data)
    route_data = add_weather_features(route_data, weather_df)
    route_data = add_lag_features(route_data, target_col="Delay_Seconds")

    X, y = build_feature_matrix(route_data, target_col="Delay_Seconds")
    dl_data = prepare_dl_data(X, y, window_size=24, train_ratio=0.7, val_ratio=0.15)

    save_scaler(dl_data["scaler"], os.path.join(outputs_dir, "scaler.pkl"))
    save_scaler(dl_data["target_scaler"], os.path.join(outputs_dir, "target_scaler.pkl"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # LSTM
    lstm_model = TransitLSTM(input_size=dl_data["input_size"], hidden_size=64,
                              num_layers=2, dropout=0.2)
    lstm_model, _ = train_model(lstm_model, dl_data["train_loader"], dl_data["val_loader"],
                                 epochs=50, lr=0.001, patience=10, device=device)
    lstm_results = evaluate_model(lstm_model, dl_data["test_loader"],
                                   dl_data["target_scaler"], device)
    save_model(lstm_model, os.path.join(outputs_dir, "lstm_model.pt"))

    # GRU
    gru_model = TransitGRU(input_size=dl_data["input_size"], hidden_size=64,
                            num_layers=2, dropout=0.2)
    gru_model, _ = train_model(gru_model, dl_data["train_loader"], dl_data["val_loader"],
                                epochs=50, lr=0.001, patience=10, device=device)
    gru_results = evaluate_model(gru_model, dl_data["test_loader"],
                                  dl_data["target_scaler"], device)
    save_model(gru_model, os.path.join(outputs_dir, "gru_model.pt"))

    # Step 5: Generate comparison report
    print("\n[5/6] Generating performance report...")
    from src.evaluation import comparison_table, save_report, plot_comparison_bar, plot_predictions
    import numpy as np

    all_results = {
        "ARIMA": arima_results["metrics"],
        "Prophet": prophet_results["metrics"],
        "LSTM": lstm_results["metrics"],
        "GRU": gru_results["metrics"],
    }
    full_table = comparison_table(all_results)
    print("\n" + "=" * 50)
    print("  PERFORMANCE REPORT")
    print("=" * 50)
    print(full_table.to_string())

    save_report(full_table, os.path.join(outputs_dir, "performance_report.csv"))

    # Save test predictions
    n = min(len(lstm_results["actuals"]), len(gru_results["actuals"]))
    test_preds = pd.DataFrame({
        "Actual": lstm_results["actuals"][:n],
        "LSTM": lstm_results["predictions"][:n],
        "GRU": gru_results["predictions"][:n],
    })
    test_preds.to_csv(os.path.join(outputs_dir, "test_predictions.csv"), index=False)

    # Step 6: Generate plots
    print("\n[6/6] Generating plots...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_comparison_bar(full_table, save_path=os.path.join(plots_dir, "full_comparison.png"))
    plt.close()

    n_points = min(96, len(lstm_results["actuals"]))
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(lstm_results["actuals"][-n_points:], label="Actual", color="black", linewidth=2.5)
    ax.plot(lstm_results["predictions"][-n_points:], label="LSTM", color="#2196F3", linewidth=1.5)
    ax.plot(gru_results["predictions"][-n_points:], label="GRU", color="#4CAF50", linewidth=1.5)
    ax.set_title("Deep Learning Models - 24h Prediction Window", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Delay (seconds)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "dl_predictions_24h.png"), dpi=150, bbox_inches="tight")
    plt.close()

    best = full_table["RMSE"].idxmin()
    print(f"\nBest model by RMSE: {best} ({full_table.loc[best, 'RMSE']:.4f})")

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)
    print(f"\nOutputs saved to: {outputs_dir}")
    print(f"Plots saved to:   {plots_dir}")
    print(f"\nTo launch the dashboard:")
    print(f"  streamlit run dashboard/app.py")
    print(f"  Then open http://localhost:8501")


if __name__ == "__main__":
    main()

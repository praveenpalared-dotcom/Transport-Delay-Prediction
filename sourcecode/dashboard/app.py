"""
Transit-AI: Real-Time Delay Prediction Dashboard
Run: streamlit run dashboard/app.py
"""

import sys
import os
import time
import io
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Transit-AI",
    page_icon="https://em-content.zobj.net/source/twitter/408/bus_1f68c.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Modern CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ---- Global ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="st-"] { font-family: 'Inter', sans-serif; }

/* Hide default hamburger + footer */
#MainMenu, footer { visibility: hidden; }

/* ---- Hero / header ---- */
.hero {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    padding: 2.5rem 2rem 2rem 2rem;
    border-radius: 18px;
    margin-bottom: 1.8rem;
    text-align: center;
    color: white;
}
.hero h1 {
    font-size: 2.6rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, #00d2ff, #3a7bd5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { color: #b0b3c5; font-size: 1.05rem; margin-top: 0.4rem; }

/* ---- KPI cards ---- */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e1e2f 0%, #2a2a40 100%);
    border: 1px solid rgba(255,255,255,0.06);
    padding: 1rem 1.2rem;
    border-radius: 14px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}
div[data-testid="stMetric"] label { color: #8b8fa3 !important; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.6px; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 700; font-size: 1.6rem; }
div[data-testid="stMetric"] [data-testid="stMetricDelta"] { font-size: 0.8rem; }

/* ---- Tabs ---- */
button[data-baseweb="tab"] { font-weight: 600 !important; font-size: 0.95rem !important; }

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] li { color: #d1d5db !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #ffffff !important; }

/* ---- Toggle buttons (replacing expanders) ---- */
div[data-testid="stButton"] button[kind="secondary"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #c0c4d6 !important;
    border-radius: 10px !important;
    text-align: left !important;
    font-size: 0.92rem !important;
    padding: 0.6rem 1rem !important;
    transition: background 0.2s;
}
div[data-testid="stButton"] button[kind="secondary"]:hover {
    background: rgba(58,123,213,0.12) !important;
    border-color: rgba(58,123,213,0.4) !important;
    color: #ffffff !important;
}

/* ---- Upload area ---- */
.upload-zone {
    border: 2px dashed rgba(58, 123, 213, 0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    background: rgba(58, 123, 213, 0.04);
    margin-bottom: 1rem;
}

/* ---- Section headers ---- */
.section-head {
    font-size: 1.3rem;
    font-weight: 700;
    margin-top: 0.5rem;
    margin-bottom: 0.3rem;
    color: #e0e0e0;
}
.section-sub {
    font-size: 0.88rem;
    color: #8b8fa3;
    margin-bottom: 1rem;
}

/* ---- Info boxes ---- */
.info-box {
    background: rgba(58, 123, 213, 0.08);
    border-left: 4px solid #3a7bd5;
    padding: 0.9rem 1.2rem;
    border-radius: 0 10px 10px 0;
    margin-bottom: 1rem;
    font-size: 0.9rem;
    color: #c0c4d6;
}

/* ---- Footer ---- */
.app-footer {
    text-align: center;
    color: #555;
    padding: 2rem 0 1rem 0;
    font-size: 0.82rem;
}

/* Dark-friendly dataframe tweaks */
.stDataFrame { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Colour palette used across charts
# ---------------------------------------------------------------------------
COLORS = {
    "actual": "#ffffff",
    "ARIMA": "#00d2ff",
    "Prophet": "#7c4dff",
    "LSTM": "#00e676",
    "GRU": "#ff9100",
    "bg": "rgba(0,0,0,0)",
    "grid": "rgba(255,255,255,0.06)",
    "text": "#b0b3c5",
}

CHART_TEMPLATE = "plotly_dark"

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

@st.cache_data
def load_prebuilt_data():
    """Load pre-generated data and model outputs."""
    data = {}
    paths = {
        "transit": "data/synthetic_transit.csv",
        "weather": "data/weather_synthetic.csv",
        "stat_preds": "outputs/statistical_predictions.csv",
        "dl_preds": "outputs/test_predictions.csv",
        "report": "outputs/performance_report.csv",
    }
    for key, rel in paths.items():
        full = os.path.join(BASE_DIR, rel)
        if os.path.exists(full):
            data[key] = pd.read_csv(full, parse_dates=["Timestamp"] if "Timestamp" in (
                pd.read_csv(full, nrows=0).columns) else False,
                index_col=0 if key == "report" else None)
    return data


def validate_transit_csv(df):
    """Check uploaded transit CSV has required columns. Returns (ok, message)."""
    required = {"Timestamp", "Delay_Seconds"}
    missing = required - set(df.columns)
    if missing:
        return False, f"Missing required columns: {', '.join(missing)}"
    try:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    except Exception:
        return False, "Could not parse 'Timestamp' column as dates."
    if not np.issubdtype(df["Delay_Seconds"].dtype, np.number):
        return False, "'Delay_Seconds' must be numeric."
    return True, "Valid"


def validate_weather_csv(df):
    required = {"Timestamp", "Weather_Condition"}
    missing = required - set(df.columns)
    if missing:
        return False, f"Missing required columns: {', '.join(missing)}"
    return True, "Valid"


def analyze_uploaded_data(transit_df, weather_df=None):
    """Run full pipeline on uploaded data and return analysis dict."""
    from src.data_pipeline import resample_by_route, prepare_route_series, check_stationarity, decompose_series
    from src.feature_engineering import add_temporal_features, add_weather_features, add_lag_features, build_feature_matrix
    from src.evaluation import compute_metrics

    analysis = {}

    transit_df["Timestamp"] = pd.to_datetime(transit_df["Timestamp"])

    # Basic stats
    analysis["n_rows"] = len(transit_df)
    analysis["date_range"] = (transit_df["Timestamp"].min(), transit_df["Timestamp"].max())
    analysis["avg_delay"] = transit_df["Delay_Seconds"].mean()
    analysis["max_delay"] = transit_df["Delay_Seconds"].max()
    analysis["min_delay"] = transit_df["Delay_Seconds"].min()
    analysis["std_delay"] = transit_df["Delay_Seconds"].std()

    has_route = "RouteID" in transit_df.columns
    has_stop = "StopID" in transit_df.columns

    if has_route:
        analysis["routes"] = sorted(transit_df["RouteID"].unique())
        analysis["route_stats"] = transit_df.groupby("RouteID")["Delay_Seconds"].agg(
            ["mean", "std", "max", "count"]).round(1)
    if has_stop:
        analysis["n_stops"] = transit_df["StopID"].nunique()

    # Hourly pattern
    transit_df["_hour"] = transit_df["Timestamp"].dt.hour
    analysis["hourly"] = transit_df.groupby("_hour")["Delay_Seconds"].agg(["mean", "std"]).reset_index()

    # Day-of-week pattern
    transit_df["_dow"] = transit_df["Timestamp"].dt.day_name()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_stats = transit_df.groupby("_dow")["Delay_Seconds"].mean().reindex(dow_order)
    analysis["dow"] = dow_stats

    # Distribution
    analysis["delay_values"] = transit_df["Delay_Seconds"].values

    # Weather merge
    if weather_df is not None and "Weather_Condition" in weather_df.columns:
        weather_df["Timestamp"] = pd.to_datetime(weather_df["Timestamp"])
        transit_df = transit_df.sort_values("Timestamp")
        weather_df = weather_df.sort_values("Timestamp")
        merged = pd.merge_asof(transit_df, weather_df[["Timestamp", "Weather_Condition"]],
                               on="Timestamp", direction="nearest")
        analysis["weather_impact"] = merged.groupby("Weather_Condition")["Delay_Seconds"].mean().sort_values()
        analysis["has_weather"] = True
    else:
        analysis["has_weather"] = False

    # Prepare a single series for modelling
    if has_route and has_stop:
        resampled = resample_by_route(transit_df, freq="15min")
        route = analysis["routes"][0]
        stops = sorted(transit_df[transit_df["RouteID"] == route]["StopID"].unique())
        stop = stops[len(stops) // 2] if stops else stops[0]
        series = prepare_route_series(resampled, route, stop)
    else:
        series = transit_df.set_index("Timestamp")["Delay_Seconds"].resample("15min").mean().ffill().bfill()
        route, stop = "N/A", "N/A"

    analysis["series"] = series
    analysis["route_used"] = route
    analysis["stop_used"] = stop

    # Stationarity
    analysis["stationarity"] = check_stationarity(series)

    # Decomposition
    if len(series.dropna()) >= 96 * 2:
        analysis["decomposition"] = decompose_series(series, period=96)

    # Run models if enough data
    if len(series) >= 200:
        test_size = min(96 * 3, len(series) // 4)
        train_s = series[:-test_size]
        test_s = series[-test_size:]
        analysis["train_series"] = train_s
        analysis["test_series"] = test_s

        model_results = {}

        # ARIMA
        try:
            from src.statistical_models import fit_arima
            arima_res = fit_arima(train_s, test_s, seasonal=True, m=96)
            model_results["ARIMA"] = arima_res
        except Exception as e:
            analysis["arima_error"] = str(e)

        # Prophet
        try:
            from src.statistical_models import fit_prophet, prepare_prophet_data
            p_train = prepare_prophet_data(train_s)
            p_test = prepare_prophet_data(test_s)
            prophet_res = fit_prophet(p_train, p_test)
            model_results["Prophet"] = prophet_res
        except Exception as e:
            analysis["prophet_error"] = str(e)

        # Deep learning
        try:
            import torch
            from src.deep_learning_model import TransitLSTM, TransitGRU, prepare_dl_data, train_model, evaluate_model

            if has_route and has_stop:
                mask = (resampled["RouteID"] == route) & (resampled["StopID"] == stop)
                rd = resampled[mask].copy().sort_values("Timestamp")
            else:
                rd = transit_df[["Timestamp", "Delay_Seconds"]].copy()

            rd = add_temporal_features(rd)
            if weather_df is not None:
                rd = add_weather_features(rd, weather_df)
            rd = add_lag_features(rd, target_col="Delay_Seconds")
            X, y = build_feature_matrix(rd, target_col="Delay_Seconds")

            if len(X) > 100:
                dl_data = prepare_dl_data(X, y, window_size=24, train_ratio=0.7, val_ratio=0.15)
                device = torch.device("cpu")

                # LSTM
                lstm_m = TransitLSTM(input_size=dl_data["input_size"], hidden_size=64,
                                     num_layers=2, dropout=0.2)
                lstm_m, lstm_hist = train_model(lstm_m, dl_data["train_loader"],
                                                dl_data["val_loader"], epochs=30,
                                                lr=0.001, patience=8, device=device)
                lstm_res = evaluate_model(lstm_m, dl_data["test_loader"],
                                          dl_data["target_scaler"], device)
                model_results["LSTM"] = lstm_res
                analysis["lstm_history"] = lstm_hist

                # GRU
                gru_m = TransitGRU(input_size=dl_data["input_size"], hidden_size=64,
                                    num_layers=2, dropout=0.2)
                gru_m, gru_hist = train_model(gru_m, dl_data["train_loader"],
                                               dl_data["val_loader"], epochs=30,
                                               lr=0.001, patience=8, device=device)
                gru_res = evaluate_model(gru_m, dl_data["test_loader"],
                                          dl_data["target_scaler"], device)
                model_results["GRU"] = gru_res
                analysis["gru_history"] = gru_hist
        except Exception as e:
            analysis["dl_error"] = str(e)

        analysis["model_results"] = model_results

    return analysis


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _base_layout(fig, height=420):
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=height,
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"], size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=11)),
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis=dict(gridcolor=COLORS["grid"], zeroline=False),
        yaxis=dict(gridcolor=COLORS["grid"], zeroline=False),
    )
    return fig


def chart_predictions(data, model_name, n_points=96):
    fig = go.Figure()
    traces_added = False

    if "stat_preds" in data:
        preds = data["stat_preds"]
        n = min(n_points, len(preds))
        x = list(range(n))
        fig.add_trace(go.Scatter(x=x, y=preds["Actual"].values[-n:],
                                 mode="lines", name="Actual",
                                 line=dict(color=COLORS["actual"], width=2.5)))
        for col in ["ARIMA", "Prophet"]:
            if col in preds.columns and model_name in (col, "All"):
                fig.add_trace(go.Scatter(x=x, y=preds[col].values[-n:],
                                         mode="lines", name=col,
                                         line=dict(color=COLORS[col], width=2)))
        traces_added = True

    if "dl_preds" in data and model_name in ("LSTM", "GRU", "All"):
        dl = data["dl_preds"]
        n = min(n_points, len(dl))
        x = list(range(n))
        if not traces_added:
            fig.add_trace(go.Scatter(x=x, y=dl["Actual"].values[-n:],
                                     mode="lines", name="Actual",
                                     line=dict(color=COLORS["actual"], width=2.5)))
        for col in ["LSTM", "GRU"]:
            if col in dl.columns and model_name in (col, "All"):
                fig.add_trace(go.Scatter(x=x, y=dl[col].values[-n:],
                                         mode="lines", name=col,
                                         line=dict(color=COLORS[col], width=2)))

    fig.update_layout(title="Predicted vs Actual Delays",
                      xaxis_title="Time Step (15-min intervals)",
                      yaxis_title="Delay (seconds)",
                      hovermode="x unified")
    return _base_layout(fig, 430)


def chart_comparison_bar(report):
    fig = go.Figure()
    for metric, color in [("RMSE", "#00d2ff"), ("MAE", "#7c4dff")]:
        if metric in report.columns:
            fig.add_trace(go.Bar(name=metric, x=report.index, y=report[metric],
                                 text=report[metric].round(2), textposition="auto",
                                 marker_color=color, marker_line_width=0))
    fig.update_layout(barmode="group", title="Model Error Comparison",
                      yaxis_title="Error (seconds)")
    return _base_layout(fig, 380)


def chart_hourly(hourly_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hourly_df["_hour"], y=hourly_df["mean"],
        mode="lines+markers", name="Mean Delay",
        line=dict(color="#00d2ff", width=3),
        fill="tozeroy", fillcolor="rgba(0,210,255,0.08)",
    ))
    if "std" in hourly_df.columns:
        fig.add_trace(go.Scatter(
            x=hourly_df["_hour"], y=hourly_df["mean"] + hourly_df["std"],
            mode="lines", name="+1 Std",
            line=dict(color="rgba(0,210,255,0.3)", width=1, dash="dash"),
        ))
    fig.add_vrect(x0=7, x1=9, fillcolor="rgba(255,0,0,0.07)",
                  annotation_text="AM Rush", annotation_position="top left",
                  annotation_font_color="#ff5252", line_width=0)
    fig.add_vrect(x0=16, x1=18, fillcolor="rgba(255,152,0,0.07)",
                  annotation_text="PM Rush", annotation_position="top left",
                  annotation_font_color="#ff9100", line_width=0)
    fig.update_layout(title="Daily Delay Pattern by Hour",
                      xaxis_title="Hour of Day", yaxis_title="Delay (seconds)")
    return _base_layout(fig, 370)


def chart_weather_impact(weather_series):
    colors_map = {"Clear": "#00e676", "Fog": "#ffee58", "Rain": "#42a5f5", "Snow": "#e0e0e0"}
    bar_colors = [colors_map.get(c, "#888") for c in weather_series.index]
    fig = go.Figure(go.Bar(x=weather_series.index, y=weather_series.values,
                           marker_color=bar_colors, text=weather_series.values.round(1),
                           textposition="auto"))
    fig.update_layout(title="Average Delay by Weather Condition",
                      xaxis_title="Condition", yaxis_title="Avg Delay (s)")
    return _base_layout(fig, 370)


def chart_dow(dow_series):
    colors_dow = ["#00d2ff"] * 5 + ["#7c4dff"] * 2
    fig = go.Figure(go.Bar(x=dow_series.index, y=dow_series.values,
                           marker_color=colors_dow,
                           text=dow_series.values.round(1), textposition="auto"))
    fig.update_layout(title="Average Delay by Day of Week",
                      xaxis_title="Day", yaxis_title="Avg Delay (s)")
    return _base_layout(fig, 370)


def chart_distribution(values):
    fig = go.Figure(go.Histogram(x=values, nbinsx=60,
                                 marker_color="#3a7bd5", marker_line_width=0,
                                 opacity=0.85))
    fig.update_layout(title="Delay Distribution",
                      xaxis_title="Delay (seconds)", yaxis_title="Frequency")
    return _base_layout(fig, 370)


def chart_route_comparison(route_stats):
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Mean", x=route_stats.index, y=route_stats["mean"],
                         marker_color="#00d2ff", text=route_stats["mean"].round(1),
                         textposition="auto"))
    fig.add_trace(go.Bar(name="Max", x=route_stats.index, y=route_stats["max"],
                         marker_color="#ff5252", text=route_stats["max"].round(1),
                         textposition="auto"))
    fig.update_layout(barmode="group", title="Delay Statistics per Route",
                      xaxis_title="Route", yaxis_title="Delay (seconds)")
    return _base_layout(fig, 380)


def chart_training_history(history, name):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=history["train_loss"], mode="lines", name="Train",
                             line=dict(color="#00d2ff", width=2)))
    fig.add_trace(go.Scatter(y=history["val_loss"], mode="lines", name="Validation",
                             line=dict(color="#ff5252", width=2)))
    fig.update_layout(title=f"{name} Training Loss", xaxis_title="Epoch", yaxis_title="MSE Loss")
    return _base_layout(fig, 340)


def chart_upload_predictions(analysis):
    """Build prediction chart from uploaded-data analysis."""
    mr = analysis.get("model_results", {})
    if not mr:
        return None

    fig = go.Figure()
    test_s = analysis.get("test_series")

    # Stat model predictions
    for name in ["ARIMA", "Prophet"]:
        if name in mr:
            preds = mr[name]["predictions"]
            n = len(preds)
            if test_s is not None:
                fig.add_trace(go.Scatter(y=test_s.values[-n:], mode="lines", name="Actual",
                                         line=dict(color=COLORS["actual"], width=2.5),
                                         showlegend=name == list(mr.keys())[0]))
            fig.add_trace(go.Scatter(y=preds.values if hasattr(preds, "values") else preds,
                                     mode="lines", name=name,
                                     line=dict(color=COLORS.get(name, "#888"), width=2)))

    # DL model predictions
    for name in ["LSTM", "GRU"]:
        if name in mr:
            preds = mr[name]["predictions"]
            actuals = mr[name].get("actuals")
            if actuals is not None and "ARIMA" not in mr and "Prophet" not in mr:
                fig.add_trace(go.Scatter(y=actuals, mode="lines", name="Actual",
                                         line=dict(color=COLORS["actual"], width=2.5),
                                         showlegend=name == "LSTM"))
            fig.add_trace(go.Scatter(y=preds, mode="lines", name=name,
                                     line=dict(color=COLORS.get(name, "#888"), width=2)))

    fig.update_layout(title="Model Predictions on Your Data",
                      xaxis_title="Time Step", yaxis_title="Delay (seconds)",
                      hovermode="x unified")
    return _base_layout(fig, 440)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    # ---- Hero ----
    st.markdown("""
    <div class="hero">
        <h1>Transit-AI</h1>
        <p>Real-Time Public Transport Delay Prediction &mdash; ARIMA &bull; Prophet &bull; LSTM &bull; GRU</p>
    </div>
    """, unsafe_allow_html=True)

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio("", ["Dashboard", "Upload & Analyze"],
                        label_visibility="collapsed",
                        captions=["View pre-built model results", "Upload your own data"])
        st.markdown("---")

    if page == "Dashboard":
        render_dashboard()
    else:
        render_upload()

    # ---- Footer ----
    st.markdown('<div class="app-footer">Transit-AI &middot; Real-Time Public Transport Delay Prediction &middot; Built with Streamlit + PyTorch</div>', unsafe_allow_html=True)


# ===================================================================
# PAGE 1 : DASHBOARD  (pre-built data)
# ===================================================================

def render_dashboard():
    data = load_prebuilt_data()

    if not data:
        st.warning("No pre-built data found. Run the pipeline first, or go to **Upload & Analyze** to use your own data.")
        st.code("python scripts/run_pipeline.py", language="bash")
        return

    # Sidebar controls
    with st.sidebar:
        st.markdown("### Filters")
        if "transit" in data:
            routes = sorted(data["transit"]["RouteID"].unique())
            sel_route = st.selectbox("Route", routes, index=routes.index("R4") if "R4" in routes else 0)
            stops = sorted(data["transit"][data["transit"]["RouteID"] == sel_route]["StopID"].unique())
            sel_stop = st.selectbox("Stop", stops, index=min(4, len(stops) - 1))
        else:
            sel_route, sel_stop = "R4", "SR4_5"

        model_options = ["All", "ARIMA", "Prophet", "LSTM", "GRU"]
        sel_model = st.selectbox("Model", model_options)
        n_points = st.slider("Display window", 24, 288, 96, help="Number of 15-min steps to display")

        st.markdown("---")
        simulate = st.checkbox("Live simulation", value=False, help="Simulate real-time data feed")

    # ---- KPI row ----
    c1, c2, c3, c4 = st.columns(4)
    if "transit" in data:
        rd = data["transit"][data["transit"]["RouteID"] == sel_route]
        c1.metric("Avg Delay", f"{rd['Delay_Seconds'].mean():.0f}s")
        c2.metric("Max Delay", f"{rd['Delay_Seconds'].max():.0f}s")
        c3.metric("Total Records", f"{len(rd):,}")
    if "report" in data:
        best = data["report"]["RMSE"].idxmin()
        c4.metric("Best Model", best, f"RMSE {data['report'].loc[best, 'RMSE']:.1f}")

    st.markdown("")

    # ---- Tabs ----
    tab_pred, tab_explore, tab_compare = st.tabs(["Predictions", "Data Explorer", "Model Comparison"])

    # ---- Tab 1: Predictions ----
    with tab_pred:
        st.plotly_chart(chart_predictions(data, sel_model, n_points), use_container_width=True)

        if simulate and "stat_preds" in data:
            st.markdown("#### Live Feed")
            placeholder = st.empty()
            pbar = st.progress(0)
            preds = data["stat_preds"]
            total = min(20, len(preds))
            for i in range(total):
                with placeholder.container():
                    cols = st.columns(3)
                    cols[0].metric("Actual", f"{preds['Actual'].iloc[i]:.1f}s")
                    if "ARIMA" in preds.columns:
                        err = preds["ARIMA"].iloc[i] - preds["Actual"].iloc[i]
                        cols[1].metric("ARIMA", f"{preds['ARIMA'].iloc[i]:.1f}s", f"{err:+.1f}s")
                    if "Prophet" in preds.columns:
                        err = preds["Prophet"].iloc[i] - preds["Actual"].iloc[i]
                        cols[2].metric("Prophet", f"{preds['Prophet'].iloc[i]:.1f}s", f"{err:+.1f}s")
                pbar.progress((i + 1) / total)
                time.sleep(1)
            st.success("Simulation complete")

    # ---- Tab 2: Data Explorer ----
    with tab_explore:
        if "transit" not in data:
            st.info("No transit data available.")
        else:
            transit = data["transit"]
            col_a, col_b = st.columns(2)

            # Hourly
            with col_a:
                tr = transit[transit["RouteID"] == sel_route].copy()
                tr["_hour"] = tr["Timestamp"].dt.hour
                hourly = tr.groupby("_hour")["Delay_Seconds"].agg(["mean", "std"]).reset_index()
                st.plotly_chart(chart_hourly(hourly), use_container_width=True)

            # Day-of-week
            with col_b:
                tr["_dow"] = tr["Timestamp"].dt.day_name()
                dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                dow = tr.groupby("_dow")["Delay_Seconds"].mean().reindex(dow_order)
                st.plotly_chart(chart_dow(dow), use_container_width=True)

            col_c, col_d = st.columns(2)

            # Weather
            with col_c:
                if "weather" in data:
                    weather = data["weather"].copy()
                    t2 = transit.copy()
                    t2["_h"] = t2["Timestamp"].dt.floor("h")
                    weather["_h"] = weather["Timestamp"].dt.floor("h")
                    merged = t2.merge(weather[["_h", "Weather_Condition"]], on="_h", how="left")
                    wi = merged.groupby("Weather_Condition")["Delay_Seconds"].mean().sort_values()
                    st.plotly_chart(chart_weather_impact(wi), use_container_width=True)

            # Distribution
            with col_d:
                vals = transit[transit["RouteID"] == sel_route]["Delay_Seconds"].values
                st.plotly_chart(chart_distribution(vals), use_container_width=True)

            # Route comparison
            if transit["RouteID"].nunique() > 1:
                route_stats = transit.groupby("RouteID")["Delay_Seconds"].agg(["mean", "std", "max"]).round(1)
                st.plotly_chart(chart_route_comparison(route_stats), use_container_width=True)

            # Raw data toggle
            if "show_raw" not in st.session_state:
                st.session_state["show_raw"] = False
            if st.button("🗂️  View Raw Data", use_container_width=True, key="raw_toggle"):
                st.session_state["show_raw"] = not st.session_state["show_raw"]
            if st.session_state["show_raw"]:
                mask = (transit["RouteID"] == sel_route) & (transit["StopID"] == sel_stop)
                st.dataframe(transit[mask].tail(200), use_container_width=True, height=300)

    # ---- Tab 3: Model Comparison ----
    with tab_compare:
        if "report" in data:
            st.plotly_chart(chart_comparison_bar(data["report"]), use_container_width=True)

            st.markdown("#### Detailed Metrics")
            report = data["report"].copy()
            st.dataframe(report.style.highlight_min(axis=0, color="rgba(0,230,118,0.25)")
                                     .format(precision=2),
                         use_container_width=True)

            # Insights
            best_rmse = report["RMSE"].idxmin()
            best_mae = report["MAE"].idxmin()
            st.markdown(f"""
            <div class="info-box">
                <strong>Key Insights:</strong><br>
                Best RMSE: <strong>{best_rmse}</strong> ({report.loc[best_rmse, 'RMSE']:.2f}s) &nbsp;|&nbsp;
                Best MAE: <strong>{best_mae}</strong> ({report.loc[best_mae, 'MAE']:.2f}s)<br>
                {'Deep learning outperforms statistical baselines.' if best_rmse in ('LSTM','GRU') else 'Statistical models are competitive with deep learning on this data.'}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Run the pipeline to generate model comparison data.")


# ===================================================================
# PAGE 2 : UPLOAD & ANALYZE
# ===================================================================

def render_upload():
    with st.sidebar:
        st.markdown("### How It Works")
        st.markdown("""
        1. Upload your transit CSV
        2. Optionally add weather data
        3. Click **Run Analysis**
        4. Models train on your data
        5. View results & insights
        """)

    st.markdown('<p class="section-head">Upload Your Data</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Upload transit delay data and our models will analyze it for you.</p>', unsafe_allow_html=True)

    # ---- Format guide (toggle instead of expander) ----
    if "show_format" not in st.session_state:
        st.session_state["show_format"] = False

    if st.button("📋  What format should my files be in?", use_container_width=True):
        st.session_state["show_format"] = not st.session_state["show_format"]

    if st.session_state["show_format"]:
        st.markdown("""
        <div style="background:rgba(58,123,213,0.07); border:1px solid rgba(58,123,213,0.25);
                    border-radius:12px; padding:1.2rem 1.5rem; margin-bottom:1rem;">

**Transit CSV** — required columns:

| Column | Description | Example |
|--------|-------------|---------|
| `Timestamp` | Date & time | `2025-03-01 08:15:00` |
| `Delay_Seconds` | Delay in seconds | `145.3` |
| `RouteID` | Route identifier *(optional)* | `R4` |
| `StopID` | Stop identifier *(optional)* | `S1` |
| `VehicleID` | Vehicle identifier *(optional)* | `V1` |

**Weather CSV** — optional:

| Column | Description | Example |
|--------|-------------|---------|
| `Timestamp` | Date & time | `2025-03-01 08:00:00` |
| `Weather_Condition` | Condition label | `Rain` |
| `Temperature_C` | Temperature *(optional)* | `18.5` |
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ---- Upload widgets ----
    col_up1, col_up2 = st.columns(2)

    with col_up1:
        st.markdown("##### Transit Data (required)")
        transit_file = st.file_uploader("Upload transit CSV", type=["csv"],
                                        key="transit_upload", label_visibility="collapsed")

    with col_up2:
        st.markdown("##### Weather Data (optional)")
        weather_file = st.file_uploader("Upload weather CSV", type=["csv"],
                                        key="weather_upload", label_visibility="collapsed")

    # ---- Sample downloads (toggle instead of expander) ----
    st.markdown("")
    if "show_samples" not in st.session_state:
        st.session_state["show_samples"] = False

    if st.button("⬇️  Don't have data? Download sample files", use_container_width=True):
        st.session_state["show_samples"] = not st.session_state["show_samples"]

    if st.session_state["show_samples"]:
        c1, c2 = st.columns(2)
        sample_transit = os.path.join(BASE_DIR, "data", "synthetic_transit.csv")
        sample_weather = os.path.join(BASE_DIR, "data", "weather_synthetic.csv")
        if os.path.exists(sample_transit):
            with open(sample_transit, "rb") as f:
                c1.download_button("Download sample transit CSV", f, "sample_transit.csv",
                                   mime="text/csv", use_container_width=True)
        if os.path.exists(sample_weather):
            with open(sample_weather, "rb") as f:
                c2.download_button("Download sample weather CSV", f, "sample_weather.csv",
                                   mime="text/csv", use_container_width=True)

    # ---- Validate & preview ----
    transit_df = None
    weather_df = None

    if transit_file:
        try:
            transit_df = pd.read_csv(transit_file)
            ok, msg = validate_transit_csv(transit_df)
            if ok:
                st.success(f"Transit file loaded: **{len(transit_df):,} rows**, {len(transit_df.columns)} columns")
                # Preview toggle
                if "show_preview" not in st.session_state:
                    st.session_state["show_preview"] = False
                if st.button("🔍  Preview uploaded data", use_container_width=True):
                    st.session_state["show_preview"] = not st.session_state["show_preview"]
                if st.session_state["show_preview"]:
                    st.dataframe(transit_df.head(50), use_container_width=True, height=250)
            else:
                st.error(f"Invalid transit file: {msg}")
                transit_df = None
        except Exception as e:
            st.error(f"Could not read file: {e}")

    if weather_file:
        try:
            weather_df = pd.read_csv(weather_file)
            ok, msg = validate_weather_csv(weather_df)
            if ok:
                st.success(f"Weather file loaded: **{len(weather_df):,} rows**")
            else:
                st.error(f"Invalid weather file: {msg}")
                weather_df = None
        except Exception as e:
            st.error(f"Could not read file: {e}")

    st.markdown("")

    # ---- Run analysis ----
    if transit_df is not None:
        if st.button("Run Analysis", type="primary", use_container_width=True):
            with st.spinner("Running analysis... training models on your data. This may take a few minutes."):
                analysis = analyze_uploaded_data(transit_df, weather_df)
                st.session_state["analysis"] = analysis

    # ---- Display results ----
    if "analysis" in st.session_state:
        render_analysis_results(st.session_state["analysis"])


def render_analysis_results(a):
    st.markdown("---")
    st.markdown('<p class="section-head">Analysis Results</p>', unsafe_allow_html=True)

    # ---- KPI row ----
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records", f"{a['n_rows']:,}")
    c2.metric("Avg Delay", f"{a['avg_delay']:.1f}s")
    c3.metric("Max Delay", f"{a['max_delay']:.0f}s")
    c4.metric("Std Dev", f"{a['std_delay']:.1f}s")
    date_range = a["date_range"]
    days = (date_range[1] - date_range[0]).days
    c5.metric("Span", f"{days} days")

    st.markdown("")

    # ---- Tabs ----
    tab_overview, tab_patterns, tab_models = st.tabs(["Overview", "Patterns & Trends", "Model Results"])

    # ---- Overview ----
    with tab_overview:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(chart_distribution(a["delay_values"]), use_container_width=True)
        with col_b:
            if "route_stats" in a:
                st.plotly_chart(chart_route_comparison(a["route_stats"]), use_container_width=True)
            else:
                st.plotly_chart(chart_dow(a["dow"]), use_container_width=True)

        # Stationarity
        stat = a["stationarity"]
        stat_color = "rgba(0,230,118,0.08)" if stat["is_stationary"] else "rgba(255,82,82,0.08)"
        stat_border = "#00e676" if stat["is_stationary"] else "#ff5252"
        st.markdown(f"""
        <div style="background:{stat_color}; border-left:4px solid {stat_border};
                    padding:0.9rem 1.2rem; border-radius:0 10px 10px 0; margin:1rem 0;">
            <strong>Stationarity Test (ADF)</strong><br>
            Test statistic: <strong>{stat['adf_statistic']}</strong> &nbsp;|&nbsp;
            p-value: <strong>{stat['p_value']}</strong> &nbsp;|&nbsp;
            Result: <strong>{stat['message']}</strong>
            <br><small style="color:#888;">A stationary series has stable statistical properties over time, which is required for ARIMA modeling.</small>
        </div>
        """, unsafe_allow_html=True)

        # Decomposition
        if "decomposition" in a:
            dec = a["decomposition"]
            fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                                subplot_titles=["Observed", "Trend", "Seasonality", "Residuals"])
            for i, (comp, color) in enumerate([(dec.observed, "#00d2ff"), (dec.trend, "#00e676"),
                                                (dec.seasonal, "#ff9100"), (dec.resid, "#ff5252")]):
                fig.add_trace(go.Scatter(y=comp.dropna().values, mode="lines",
                                         line=dict(color=color, width=1.5), showlegend=False), row=i+1, col=1)
            fig.update_layout(height=550)
            _base_layout(fig, 550)
            fig.update_layout(title="Time-Series Decomposition")
            st.plotly_chart(fig, use_container_width=True)

    # ---- Patterns ----
    with tab_patterns:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(chart_hourly(a["hourly"]), use_container_width=True)
        with col_b:
            st.plotly_chart(chart_dow(a["dow"]), use_container_width=True)

        if a["has_weather"]:
            st.plotly_chart(chart_weather_impact(a["weather_impact"]), use_container_width=True)

        # Route stats table
        if "route_stats" in a:
            st.markdown("#### Route Statistics")
            st.dataframe(a["route_stats"].style.format(precision=1)
                                               .highlight_max(subset=["mean"], color="rgba(255,82,82,0.25)")
                                               .highlight_min(subset=["mean"], color="rgba(0,230,118,0.25)"),
                         use_container_width=True)

    # ---- Model Results ----
    with tab_models:
        mr = a.get("model_results", {})

        if not mr:
            st.warning("Not enough data to train models (need at least 200 data points after resampling).")

            for err_key in ["arima_error", "prophet_error", "dl_error"]:
                if err_key in a:
                    st.error(f"{err_key}: {a[err_key]}")
            return

        # Prediction chart
        pred_fig = chart_upload_predictions(a)
        if pred_fig:
            st.plotly_chart(pred_fig, use_container_width=True)

        # Metrics table
        metrics_data = {name: res["metrics"] for name, res in mr.items()}
        from src.evaluation import comparison_table
        report = comparison_table(metrics_data)

        st.markdown("#### Performance Metrics")
        st.dataframe(report.style.highlight_min(axis=0, color="rgba(0,230,118,0.25)")
                                 .format(precision=2),
                     use_container_width=True)

        st.plotly_chart(chart_comparison_bar(report), use_container_width=True)

        # Best model insight
        best_rmse = report["RMSE"].idxmin()
        best_mae = report["MAE"].idxmin()
        st.markdown(f"""
        <div class="info-box">
            <strong>Analysis Complete</strong><br>
            Best by RMSE: <strong>{best_rmse}</strong> ({report.loc[best_rmse, 'RMSE']:.2f}s) &nbsp;|&nbsp;
            Best by MAE: <strong>{best_mae}</strong> ({report.loc[best_mae, 'MAE']:.2f}s)<br>
            Analyzed route <strong>{a['route_used']}</strong>, stop <strong>{a['stop_used']}</strong>.
            {'Deep learning models captured temporal dependencies better.' if best_rmse in ('LSTM','GRU') else 'Statistical models performed competitively on your dataset.'}
        </div>
        """, unsafe_allow_html=True)

        # Training history
        col_h1, col_h2 = st.columns(2)
        if "lstm_history" in a:
            with col_h1:
                st.plotly_chart(chart_training_history(a["lstm_history"], "LSTM"), use_container_width=True)
        if "gru_history" in a:
            with col_h2:
                st.plotly_chart(chart_training_history(a["gru_history"], "GRU"), use_container_width=True)

        # Download report
        csv_buf = report.to_csv()
        st.download_button("Download Performance Report (CSV)", csv_buf,
                           "performance_report.csv", "text/csv", use_container_width=True)


if __name__ == "__main__":
    main()

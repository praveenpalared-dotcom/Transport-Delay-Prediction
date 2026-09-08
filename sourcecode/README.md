# Transit-AI: Real-Time Public Transport Delay Prediction

A machine learning project that predicts public transport delays using time-series forecasting (ARIMA/Prophet) and deep learning (LSTM/GRU) with PyTorch.

## Project Structure

```
Transit-ai/
├── data/                          # Generated synthetic datasets
│   ├── synthetic_transit.csv      # GTFS-like transit delay data
│   └── weather_synthetic.csv      # Weather condition data
├── src/                           # Source modules
│   ├── data_generator.py          # Synthetic data generator
│   ├── data_pipeline.py           # Resampling, imputation, stationarity
│   ├── feature_engineering.py     # Temporal, weather, lag features
│   ├── statistical_models.py      # ARIMA/SARIMA + Prophet
│   ├── deep_learning_model.py     # PyTorch LSTM/GRU
│   └── evaluation.py              # RMSE/MAE metrics & plots
├── notebooks/
│   ├── 01_Statistical_Models.ipynb
│   └── 02_Deep_Learning_Model.ipynb
├── dashboard/
│   └── app.py                     # Streamlit live dashboard
├── scripts/
│   └── run_pipeline.py            # End-to-end CLI runner
├── outputs/                       # Model artifacts, plots, reports
├── requirements.txt
├── setup.sh
└── README.md
```

## Quick Start

### Option A: One-Command Setup

```bash
cd /Users/jay/Documents/Transit-ai
chmod +x setup.sh
./setup.sh
```

### Option B: Manual Setup

#### Step 1: Create Virtual Environment

```bash
cd /Users/jay/Documents/Transit-ai
python3 -m venv .venv
source .venv/bin/activate
```

#### Step 2: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### Step 3: Generate Synthetic Data

```bash
python3 src/data_generator.py
```

This creates two CSV files in `data/`:
- `synthetic_transit.csv` — 30 days of transit delay data (5 routes, 10 stops each)
- `weather_synthetic.csv` — Matching weather conditions

#### Step 4: Run the Full Pipeline

```bash
python3 scripts/run_pipeline.py
```

This trains all 4 models (ARIMA, Prophet, LSTM, GRU), generates the comparison report, and saves plots.

#### Step 5: Run the Notebooks (Alternative)

```bash
jupyter notebook notebooks/
```

Run in order:
1. `01_Statistical_Models.ipynb` — ARIMA + Prophet
2. `02_Deep_Learning_Model.ipynb` — LSTM + GRU + final comparison

#### Step 6: Launch the Dashboard (Live Link)

```bash
streamlit run dashboard/app.py
```

Open **http://localhost:8501** in your browser.

## Making the Dashboard Publicly Accessible

### Option 1: ngrok (Instant Public URL)

```bash
pip install pyngrok
ngrok http 8501
```

This gives you a public URL like `https://abc123.ngrok-free.app`.

### Option 2: Local Network Access

```bash
streamlit run dashboard/app.py --server.address 0.0.0.0
```

Access from any device on the same network at `http://<your-ip>:8501`.

### Option 3: Streamlit Community Cloud (Free Hosting)

1. Push this project to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and point to `dashboard/app.py`

## Models Implemented

| Model | Type | Description |
|-------|------|-------------|
| **ARIMA/SARIMA** | Statistical | Auto-tuned with pmdarima, captures seasonality |
| **Prophet** | Statistical | Meta's library for time-series with holidays |
| **LSTM** | Deep Learning | 2-layer Long Short-Term Memory (PyTorch) |
| **GRU** | Deep Learning | 2-layer Gated Recurrent Unit (PyTorch) |

## Deliverables

1. **Forecasting Notebooks** — `notebooks/01_Statistical_Models.ipynb` and `notebooks/02_Deep_Learning_Model.ipynb`
2. **Performance Report** — `outputs/performance_report.csv` (RMSE, MAE, MAPE for all models)
3. **Visualizations** — Actual vs Predicted plots in `outputs/plots/`
4. **Live Dashboard** — Streamlit app at `http://localhost:8501`

## Tech Stack

- **Python 3.10+**
- **Pandas** — Time-series manipulation
- **Statsmodels** — ADF test, decomposition
- **pmdarima** — Auto-ARIMA
- **Prophet** — Facebook's forecasting library
- **PyTorch** — LSTM/GRU deep learning
- **Scikit-Learn** — Preprocessing, scaling
- **Streamlit** — Interactive dashboard
- **Plotly** — Interactive charts
- **Matplotlib/Seaborn** — Static visualizations

"""
Deep Learning Module
PyTorch LSTM and GRU models for transit delay sequence prediction.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import os
import pickle


class TransitLSTM(nn.Module):
    """LSTM model for delay prediction."""

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        # Use last time step output
        out = self.fc(lstm_out[:, -1, :])
        return out.squeeze(-1)


class TransitGRU(nn.Module):
    """GRU model for delay prediction."""

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        out = self.fc(gru_out[:, -1, :])
        return out.squeeze(-1)


def create_sliding_windows(data, window_size=24):
    """
    Transform data into sliding window sequences for supervised learning.
    data: 2D numpy array (timesteps, features) where last column is target.
    Returns X (batch, window_size, features-1), y (batch,)
    """
    X, y = [], []
    for i in range(len(data) - window_size):
        window = data[i : i + window_size]
        target = data[i + window_size, -1]  # Last column is target
        X.append(window[:, :-1])  # All columns except target
        y.append(target)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def prepare_dl_data(feature_matrix, target, window_size=24,
                    train_ratio=0.7, val_ratio=0.15):
    """
    Prepare data for deep learning: scale, create windows, split, make DataLoaders.
    Returns dict with loaders, scalers, and split info.
    """
    # Combine features and target
    data = feature_matrix.copy()
    data["target"] = target.values

    # Scale all columns
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data.values)

    # Target scaler (for inverse transform of predictions)
    target_scaler = MinMaxScaler()
    target_scaler.fit(target.values.reshape(-1, 1))

    # Create sliding windows
    X, y = create_sliding_windows(scaled_data, window_size)

    # Split
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    # Create DataLoaders
    batch_size = 64
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
        batch_size=batch_size, shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
        batch_size=batch_size, shuffle=False,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "scaler": scaler,
        "target_scaler": target_scaler,
        "input_size": X.shape[2],
        "X_test": X_test,
        "y_test": y_test,
        "window_size": window_size,
    }


def train_model(model, train_loader, val_loader, epochs=50, lr=0.001,
                patience=10, device=None):
    """
    Train a PyTorch model with early stopping and LR scheduling.
    Returns (model, training_history).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        # Training
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def evaluate_model(model, test_loader, target_scaler, device=None):
    """
    Evaluate model on test data. Returns predictions in original scale.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    all_preds = []
    all_actuals = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            pred = model(X_batch)
            all_preds.extend(pred.cpu().numpy())
            all_actuals.extend(y_batch.numpy())

    # Inverse transform
    preds_original = target_scaler.inverse_transform(
        np.array(all_preds).reshape(-1, 1)
    ).flatten()
    actuals_original = target_scaler.inverse_transform(
        np.array(all_actuals).reshape(-1, 1)
    ).flatten()

    # Clip negative predictions
    preds_original = np.clip(preds_original, 0, None)

    from src.evaluation import compute_metrics
    metrics = compute_metrics(actuals_original, preds_original)

    return {
        "predictions": preds_original,
        "actuals": actuals_original,
        "metrics": metrics,
    }


def save_model(model, path):
    """Save PyTorch model state dict."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def save_scaler(scaler, path):
    """Save sklearn scaler."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scaler, f)

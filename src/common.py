"""Shared loading helpers and metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features import build_features, daily_market_table, flag_rate_outliers

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
REPORTS = ROOT / "reports"


def load_all():
    """Load raw files, flag target outliers and build feature matrices."""
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    train["is_outlier"] = flag_rate_outliers(train)
    market = daily_market_table(train, valid)
    X_train = build_features(train, market)
    X_valid = build_features(valid, market)
    return train, valid, market, X_train, X_valid


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(100 * np.mean(ape)),
        "MedAPE_%": float(100 * np.median(ape)),
        "Bias_%": float(100 * (np.sum(y_pred) / np.sum(y_true) - 1)),
        "n": int(len(y_true)),
    }

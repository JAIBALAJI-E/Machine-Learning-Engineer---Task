"""Data cleaning and feature engineering for the freight-rate model.

Every transformation here uses only load features (never the target), so the
same code runs on training data, the 12,000 validation loads and the fixed
December chart inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
ORIGIN_DATE = pd.Timestamp("2025-01-01")
WEIGHT_CAP = 47_500.0


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Fix input-side data-quality issues (applies to train AND prediction data).

    * weight < 0      -> sign-entry error: the absolute values follow the same
                         distribution and rate relationship as positive weights.
    * weight missing  -> left as NaN (LightGBM routes missing values natively)
                         and flagged.
    * market_index NaN -> imputed with that day's mean market_index; the index
                         is a daily market level (+-0.025 noise across loads).
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs().clip(upper=WEIGHT_CAP)
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    return out


def flag_rate_outliers(df: pd.DataFrame, threshold: float = 0.5) -> pd.Series:
    """Flag posted_rate values that are off by a multiplicative factor.

    A simple log-linear baseline (log distance + equipment) is fitted on the
    plausible core of the data; rows whose log residual exceeds `threshold`
    (rate off by >1.65x) are flagged. The residual distribution is sharply
    bimodal: ~98.6% sit within +-0.2 and the rest are 0.17x-0.33x or 2x-5.3x
    the expected rate, with almost nothing in between.
    """
    rpm = df["posted_rate"] / df["distance"]
    core = rpm.between(1.2, 5.0)
    X = _baseline_design(df)
    beta = np.linalg.lstsq(X[core], np.log(df.loc[core, "posted_rate"]), rcond=None)[0]
    resid = np.log(df["posted_rate"]) - X @ beta
    return pd.Series(np.abs(resid) > threshold, index=df.index)


def _baseline_design(df: pd.DataFrame) -> np.ndarray:
    ld = np.log(df["distance"].to_numpy())
    eq = [(df["equipment"] == e).to_numpy(float) for e in EQUIPMENT[1:]]
    return np.column_stack([np.ones(len(df)), ld, ld**2, *eq])


# --------------------------------------------------------------------------- #
# Market-level features (built from every load we have features for)
# --------------------------------------------------------------------------- #
def daily_market_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """Daily market_index mean plus trailing averages.

    Uses only the market_index *feature* (available for validation loads too),
    never the target, so it is legitimate at prediction time.
    """
    allrows = pd.concat([f[["date", "market_index"]] for f in frames])
    allrows["date"] = pd.to_datetime(allrows["date"])
    daily = allrows.groupby("date")["market_index"].mean().sort_index()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx).interpolate()
    table = pd.DataFrame({"mi_day": daily})
    table["mi_roll7"] = daily.rolling(7, min_periods=1).mean()
    table["mi_roll28"] = daily.rolling(28, min_periods=1).mean()
    table["mi_dev_week"] = table["mi_day"] - table["mi_roll7"]
    table.index.name = "date"
    return table


# --------------------------------------------------------------------------- #
# Feature construction
# --------------------------------------------------------------------------- #
def _haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Calendar features that generalise to unseen months.

    Month number / day-of-year are deliberately NOT used: training covers
    Jan-Oct only, so a tree would map Nov/Dec onto Oct. Instead the quarter-end
    cycle is encoded explicitly (rates ramp up through Mar, Jun and Sep and
    reset on the 1st), which transfers to December, the next quarter-end month.
    """
    d = pd.to_datetime(dates)
    month_in_q = (d.dt.month - 1) % 3 + 1
    dim = d.dt.days_in_month
    q_end = d.dt.to_period("Q").dt.end_time.dt.normalize()
    return pd.DataFrame(
        {
            "dow": d.dt.dayofweek,
            "day_of_month": d.dt.day,
            "month_frac": (d.dt.day - 1) / (dim - 1),
            "month_in_quarter": month_in_q,
            "qe_ramp": np.where(month_in_q == 3, (d.dt.day - 1) / (dim - 1), 0.0),
            "days_to_q_end": (q_end - d).dt.days,
            "t_days": (d - ORIGIN_DATE).dt.days,
        },
        index=dates.index,
    )


FEATURES = [
    "distance", "log_distance", "equipment_code", "weight", "weight_missing",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "d_lat", "d_lon", "circuity",
    "market_index", "market_index_missing", "mi_day", "mi_roll7", "mi_roll28", "mi_dev_week",
    "quote_signal",
    "dow", "day_of_month", "month_frac", "month_in_quarter", "qe_ramp", "days_to_q_end",
]


def build_features(df: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix (FEATURES columns) plus t_days for detrending."""
    out = clean_inputs(df)
    out = out.join(market, on="date")
    out["market_index"] = out["market_index"].fillna(out["mi_day"])
    out["log_distance"] = np.log(out["distance"])
    out["equipment_code"] = out["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)}).astype(int)
    out["d_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["d_lon"] = out["delivery_lon"] - out["pickup_lon"]
    hav = _haversine_miles(out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"])
    # coordinates are approximate (jittered); cap the ratio so tiny straight-line
    # distances (e.g. New York-Allentown, 0.9 mi apart) do not explode it
    out["circuity"] = (out["distance"] / np.maximum(hav, 1.0)).clip(upper=3.0)
    out = out.join(calendar_features(out["date"]))
    return out[FEATURES + ["t_days"]]

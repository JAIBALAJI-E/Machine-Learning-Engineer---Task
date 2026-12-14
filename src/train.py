"""Train the final model on all clean Jan-Oct loads and write predictions.

Outputs
  validation_predictions.csv          load_id,predicted_rate for the 12,000 loads
  data/december_chart_inputs.csv      predicted_rate filled for the 31 fixed rows
  outputs/model.joblib                fitted model
  reports/feature_importance.csv

Usage:  python src/train.py
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from common import DATA, OUTPUTS, REPORTS, ROOT, load_all
from features import build_features
from model import BlendModel

N_ROUNDS = 390          # chosen by src/validate.py (min mean out-of-time L1)
SEEDS = (0, 1, 2, 3, 4)


def december_frame(train: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """Turn the fixed December chart rows into full model inputs.

    The chart file only gives pickup, delivery, distance, equipment, weight and
    date. Missing model inputs are filled from information that exists at
    prediction time:
      * city coordinates: looked up from the load data (both cities are known);
      * market_index: NaN -> imputed with that day's mean market_index from the
        validation loads (exactly how missing market_index is handled anywhere);
      * quote_signal: median quote_signal for the Lexington->Fort Wayne lane
        (falls back to the global median if the lane is absent).
    """
    chart = pd.read_csv(DATA / "december_chart_inputs.csv")
    both = pd.concat([train, valid])
    coords = pd.concat([
        both[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        both[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).groupby("city").median()
    lane = both[(both.pickup == chart.pickup.iloc[0]) & (both.delivery == chart.delivery.iloc[0])]
    qs = float(lane.quote_signal.median()) if len(lane) else float(both.quote_signal.median())

    frame = chart.drop(columns="predicted_rate").copy()
    frame["pickup_lat"] = frame.pickup.map(coords.lat)
    frame["pickup_lon"] = frame.pickup.map(coords.lon)
    frame["delivery_lat"] = frame.delivery.map(coords.lat)
    frame["delivery_lon"] = frame.delivery.map(coords.lon)
    frame["market_index"] = np.nan
    frame["quote_signal"] = qs
    return chart, frame, {"lane_loads": int(len(lane)), "quote_signal_used": qs}


def main():
    train, valid, market, X, Xv = load_all()
    clean = ~train["is_outlier"].to_numpy()
    y = train["posted_rate"].to_numpy()

    model = BlendModel(n_estimators=N_ROUNDS, seeds=SEEDS).fit(X[clean], y[clean])
    print(f"Trained on {clean.sum():,} clean loads; trend = {model.gbm.slope_per_day_ * 365:+.3f} log-rate/yr")

    # ---- 12,000 validation loads -------------------------------------------
    pred = model.predict(Xv)
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    out = template[["load_id"]].merge(pd.DataFrame({"load_id": valid.load_id, "predicted_rate": pred}),
                                      on="load_id", how="left")
    assert out.predicted_rate.notna().all() and len(out) == 12_000 and (out.predicted_rate > 0).all()
    out["predicted_rate"] = out.predicted_rate.round(2)
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print("Wrote validation_predictions.csv", out.predicted_rate.describe().round(1).to_dict())

    # ---- fixed December chart ------------------------------------------------
    chart, frame, info = december_frame(train, valid)
    dec_pred = model.predict(build_features(frame, market))
    chart["predicted_rate"] = np.round(dec_pred, 2)
    chart.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print("December chart:", chart.predicted_rate.min(), "-", chart.predicted_rate.max())

    # ---- artefacts -------------------------------------------------------------
    OUTPUTS.mkdir(exist_ok=True)
    joblib.dump(model, OUTPUTS / "model.joblib")
    model.gbm.feature_importance().to_csv(REPORTS / "feature_importance.csv", header=["gain_share"])
    json.dump({"n_train": int(clean.sum()), "n_rounds": N_ROUNDS, "seeds": list(SEEDS),
               "trend_per_year": model.gbm.slope_per_day_ * 365, "december_inputs": info},
              open(REPORTS / "final_model.json", "w"), indent=2)


if __name__ == "__main__":
    main()

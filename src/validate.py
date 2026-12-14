"""Out-of-time backtesting of candidate models.

The 12,000 loads to predict are Nov-Dec 2025, i.e. strictly AFTER the Jan-Oct
development data. A random split would leak future market conditions into
training and overstate accuracy, so model selection uses rolling-origin,
out-of-time folds with the same 2-month horizon:

    fold A: train Jan-Apr  -> test May-Jun
    fold B: train Jan-Jun  -> test Jul-Aug
    fold C: train Jan-Aug  -> test Sep-Oct   (contains a quarter-end month, like Dec)

Plus two diagnostics:
  * random 5-fold CV (to show how optimistic a leaky split would be)
  * unseen-city test: 12% of validation loads touch 8 cities absent from
    training; we mimic this by dropping 8 random cities from fold C's training
    data and scoring the test loads that touch them.

Usage:  python src/validate.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import OUTPUTS, REPORTS, load_all, metrics
from features import FEATURES
from model import BlendModel, DetrendedLGBM, LogLinearBaseline, MedianRpmBaseline

FOLDS = {
    "A: Jan-Apr -> May-Jun": ("2025-04-30", "2025-06-30"),
    "B: Jan-Jun -> Jul-Aug": ("2025-06-30", "2025-08-31"),
    "C: Jan-Aug -> Sep-Oct": ("2025-08-31", "2025-10-31"),
}
NO_QUARTER = [f for f in FEATURES if f not in ("month_in_quarter", "qe_ramp", "days_to_q_end")]
MAX_ROUNDS = 3000


def candidates(rounds):
    return {
        "Median $/mile (equip x distance band)": lambda: MedianRpmBaseline(),
        "Log-linear OLS": lambda: LogLinearBaseline(),
        "LightGBM (no detrend)": lambda: DetrendedLGBM(n_estimators=rounds, seeds=(0,), detrend=False),
        "LightGBM (no quarter-end feats)": lambda: DetrendedLGBM(n_estimators=rounds, seeds=(0,), features=NO_QUARTER),
        "LightGBM detrended": lambda: DetrendedLGBM(n_estimators=rounds, seeds=(0,)),
        "Blend 0.7 LightGBM + 0.3 OLS (final)": lambda: BlendModel(n_estimators=rounds, seeds=(0,)),
    }


def main():
    train, valid, market, X, Xv = load_all()
    clean = ~train["is_outlier"].to_numpy()
    y = train["posted_rate"].to_numpy()
    dates = train["date"]
    print(f"Outliers flagged: {(~clean).sum()} of {len(train)} ({100 * (~clean).mean():.2f}%)")

    # ---- 1) choose the number of boosting rounds on the out-of-time folds ----
    curves = []
    for fold, (cut, end) in FOLDS.items():
        tr = (dates <= cut).to_numpy() & clean
        te = ((dates > cut) & (dates <= end)).to_numpy() & clean
        m = DetrendedLGBM(n_estimators=MAX_ROUNDS, seeds=(0,)).fit(X[tr], y[tr], eval_set=(X[te], y[te]))
        curves.append(m.curves_[0])
    final_curve = np.mean(curves, axis=0)
    best_rounds = int(np.argmin(final_curve) + 1)
    print(f"Best boosting rounds (min mean out-of-time L1): {best_rounds}")

    # ---- 2) compare candidate models fold by fold -----------------------------
    rows = []
    for fold, (cut, end) in FOLDS.items():
        tr = (dates <= cut).to_numpy() & clean
        te_all = ((dates > cut) & (dates <= end)).to_numpy()
        te = te_all & clean
        for name, make in candidates(best_rounds).items():
            m = make().fit(X[tr], y[tr])
            rows.append({"fold": fold, "model": name, "subset": "clean", **metrics(y[te], m.predict(X[te]))})
            rows.append({"fold": fold, "model": name, "subset": "all rows (incl. outliers)",
                         **metrics(y[te_all], m.predict(X[te_all]))})
            print(f"{fold:24s} {name:38s} MAE={rows[-2]['MAE']:.1f} MAPE={rows[-2]['MAPE_%']:.2f}%")

    res = pd.DataFrame(rows)
    summary = (res[res.subset == "clean"].groupby("model")[["MAE", "RMSE", "MAPE_%", "MedAPE_%", "Bias_%"]]
               .mean().sort_values("MAE"))
    print("\nMean over out-of-time folds (clean rows):\n", summary.round(2).to_string())

    # ---- random K-fold (leaky) for comparison --------------------------------
    kf_rows = []
    Xc, yc = X[clean].reset_index(drop=True), y[clean]
    for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(Xc)):
        m = BlendModel(n_estimators=best_rounds, seeds=(0,)).fit(Xc.iloc[a], yc[a])
        kf_rows.append(metrics(yc[b], m.predict(Xc.iloc[b])))
    kfold = pd.DataFrame(kf_rows).mean(numeric_only=True).to_dict()
    print("\nRandom 5-fold (optimistic):", {k: round(v, 2) for k, v in kfold.items()})

    # ---- unseen-city diagnostic ---------------------------------------------
    cut, end = FOLDS["C: Jan-Aug -> Sep-Oct"]
    rng = np.random.default_rng(42)
    cities = np.array(sorted(set(train.pickup) | set(train.delivery)))
    held = set(rng.choice(cities, 8, replace=False))
    touches = (train.pickup.isin(held) | train.delivery.isin(held)).to_numpy()
    tr_full = (dates <= cut).to_numpy() & clean
    te = ((dates > cut) & (dates <= end)).to_numpy() & clean & touches
    m_seen = BlendModel(n_estimators=best_rounds, seeds=(0,)).fit(X[tr_full], y[tr_full])
    m_unseen = BlendModel(n_estimators=best_rounds, seeds=(0,)).fit(X[tr_full & ~touches], y[tr_full & ~touches])
    unseen = {
        "held_out_cities": sorted(held),
        "test_loads": int(te.sum()),
        "cities_seen_in_training": metrics(y[te], m_seen.predict(X[te])),
        "cities_unseen_in_training": metrics(y[te], m_unseen.predict(X[te])),
    }
    print("\nUnseen-city check:", json.dumps({k: v for k, v in unseen.items() if k != "held_out_cities"}, indent=1))

    # ---- save -----------------------------------------------------------------
    OUTPUTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / "backtest_by_fold.csv", index=False)
    summary.to_csv(REPORTS / "backtest_summary.csv")
    json.dump({"best_rounds": best_rounds, "random_kfold": kfold, "unseen_city": unseen,
               "outliers_flagged": int((~clean).sum())},
              open(REPORTS / "validation_results.json", "w"), indent=2)
    pd.DataFrame({"round": np.arange(1, len(final_curve) + 1), "mean_val_l1_log": final_curve}).to_csv(
        REPORTS / "learning_curve.csv", index=False)


if __name__ == "__main__":
    main()

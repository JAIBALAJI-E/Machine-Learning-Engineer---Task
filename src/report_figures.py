"""EDA / validation figures used in the written report.

Usage:  python src/report_figures.py   (after validate.py and train.py)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import REPORTS, load_all, metrics
from features import _baseline_design
from model import BlendModel
from validate import FOLDS

FIG = REPORTS / "figures"
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9.5, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _grid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_market_level(train, X):
    """Daily rate level (after distance/equipment/weight) vs. daily market index."""
    c = train[~train.is_outlier].copy()
    w = X.loc[c.index, "weight"].fillna(X["weight"].median()) / 1e4
    D = np.column_stack([_baseline_design(c), w])
    beta = np.linalg.lstsq(D, np.log(c.posted_rate), rcond=None)[0]
    c["res"] = np.log(c.posted_rate) - D @ beta
    daily = c.groupby("date").agg(level=("res", "mean"))
    daily["level"] = 100 * (np.exp(daily.level) - 1)
    daily = daily.join(X.loc[c.index].assign(date=c.date).groupby("date")[["mi_day"]].first())

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"hspace": 0.25})
    for ax in (a1, a2):
        for m in (3, 6, 9):
            ax.axvspan(pd.Timestamp(f"2025-{m:02d}-01"), pd.Timestamp(f"2025-{m:02d}-01") + pd.offsets.MonthEnd(0),
                       color="#fde3d6", zorder=0, lw=0)
        _grid(ax)
    a1.plot(daily.index, daily.level, color=BLUE, lw=1.3)
    a1.set_title("Daily rate level vs. average (distance, equipment and weight removed)")
    a1.set_ylabel("% vs. average")
    a1.text(pd.Timestamp("2025-03-02"), daily.level.max() * 0.98, "quarter-end months", color=ORANGE, fontsize=8.5, va="top")
    a2.plot(daily.index, daily.mi_day, color=INK2, lw=1.1)
    a2.set_title("Daily mean market_index (weekly cycle, spring peak)")
    a2.set_ylabel("market_index")
    fig.savefig(FIG / "market_level.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_outliers(train):
    D = _baseline_design(train)
    rpm = train.posted_rate / train.distance
    core = rpm.between(1.2, 5)
    beta = np.linalg.lstsq(D[core], np.log(train.posted_rate[core]), rcond=None)[0]
    r = np.log(train.posted_rate) - D @ beta
    fig, ax = plt.subplots(figsize=(9, 3.2))
    bins = np.linspace(-2.2, 2.2, 89)
    ax.hist(r[np.abs(r) <= 0.5], bins=bins, color=BLUE, label="kept")
    ax.hist(r[np.abs(r) > 0.5], bins=bins, color=ORANGE, label="flagged as outlier (|log residual| > 0.5)")
    ax.set_yscale("log")
    for x in (-0.5, 0.5):
        ax.axvline(x, color=INK2, lw=1, ls="--")
    ax.set_title("posted_rate residual vs. a distance/equipment baseline (log scale counts)")
    ax.set_xlabel("log(posted_rate / baseline)")
    ax.set_ylabel("loads")
    ax.legend(frameon=False, loc="upper left")
    _grid(ax)
    fig.savefig(FIG / "outliers.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_backtest():
    s = pd.read_csv(REPORTS / "backtest_summary.csv", index_col=0).sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 3.0))
    colors = [ORANGE if "final" in m else BLUE for m in s.index]
    ax.barh(s.index, s.MAE, color=colors, height=0.62)
    for i, (mae, mape) in enumerate(zip(s.MAE, s["MAPE_%"])):
        ax.text(mae + 1.5, i, f"${mae:.0f}  ({mape:.2f}% MAPE)", va="center", color=INK, fontsize=8.5)
    ax.set_xlim(0, s.MAE.max() * 1.3)
    ax.set_xlabel("MAE ($), mean of 3 out-of-time folds")
    ax.set_title("Out-of-time backtest: lower is better")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "backtest.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def permutation_importance(train, X):
    """Permutation importance in $ MAE on fold C (Sep-Oct), the most December-like fold."""
    cut, end = FOLDS["C: Jan-Aug -> Sep-Oct"]
    clean = ~train.is_outlier.to_numpy()
    y = train.posted_rate.to_numpy()
    tr = (train.date <= cut).to_numpy() & clean
    te = ((train.date > cut) & (train.date <= end)).to_numpy() & clean
    m = BlendModel(seeds=(0,)).fit(X[tr], y[tr])
    Xte, yte = X[te].copy(), y[te]
    base = metrics(yte, m.predict(Xte))["MAE"]
    groups = {
        "distance (distance, log_distance, circuity)": ["distance", "log_distance", "circuity"],
        "equipment": ["equipment_code"],
        "weight": ["weight", "weight_missing"],
        "geography (lat/lon, d_lat, d_lon)": ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "d_lat", "d_lon"],
        "market index (load + daily + rolling)": ["market_index", "mi_day", "mi_roll7", "mi_roll28", "mi_dev_week"],
        "quote_signal": ["quote_signal"],
        "quarter-end cycle": ["month_in_quarter", "qe_ramp", "days_to_q_end"],
        "day of week / month position": ["dow", "day_of_month", "month_frac"],
    }
    rng = np.random.default_rng(0)
    rows = []
    for name, cols in groups.items():
        Xp = Xte.copy()
        perm = rng.permutation(len(Xp))
        Xp[cols] = Xp[cols].to_numpy()[perm]
        rows.append({"feature group": name, "MAE increase ($)": metrics(yte, m.predict(Xp))["MAE"] - base})
    out = pd.DataFrame(rows).sort_values("MAE increase ($)", ascending=False)
    out.to_csv(REPORTS / "permutation_importance.csv", index=False)
    print(out.round(1).to_string(index=False), "\nbase MAE", round(base, 1))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    train, valid, market, X, Xv = load_all()
    fig_market_level(train, X)
    fig_outliers(train)
    fig_backtest()
    permutation_importance(train, X)


if __name__ == "__main__":
    main()

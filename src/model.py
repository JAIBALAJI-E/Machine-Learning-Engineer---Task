"""Model definitions: baselines and the final detrended LightGBM ensemble."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURES, EQUIPMENT

LGB_PARAMS = dict(
    objective="regression",       # on log(rate): exp(prediction) ~ conditional median
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
)


class MedianRpmBaseline:
    """Naive benchmark: median rate-per-mile by equipment x distance band."""

    bins = [0, 250, 500, 750, 1000, 1500, 2000, 10_000]

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        key = self._key(X)
        self.table_ = pd.Series(y / X["distance"].to_numpy()).groupby(key.to_numpy()).median()
        self.global_ = float(np.median(y / X["distance"].to_numpy()))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        rpm = self._key(X).map(self.table_).fillna(self.global_).to_numpy()
        return rpm * X["distance"].to_numpy()

    def _key(self, X):
        band = pd.cut(X["distance"], self.bins, labels=False)
        return X["equipment_code"].astype(str) + "_" + band.astype(str)


class LogLinearBaseline:
    """Interpretable benchmark: OLS on log(rate)."""

    def _design(self, X):
        ld = X["log_distance"].to_numpy()
        w = X["weight"].fillna(X["weight"].median()).to_numpy() / 1e4
        eq = [(X["equipment_code"] == i).to_numpy(float) for i in range(1, len(EQUIPMENT))]
        return np.column_stack([
            np.ones(len(X)), ld, ld**2, w, *eq, X["mi_day"], X["qe_ramp"], X["t_days"] / 365,
            X["pickup_lat"], X["pickup_lon"], X["delivery_lat"], X["delivery_lon"],
        ])

    def fit(self, X, y):
        self.beta_ = np.linalg.lstsq(self._design(X), np.log(y), rcond=None)[0]
        return self

    def predict(self, X):
        return np.exp(self._design(X) @ self.beta_)


class DetrendedLGBM:
    """LightGBM on log(rate) with an explicit linear time trend.

    Trees cannot extrapolate a trend beyond the training window (Nov/Dec would
    be frozen at the late-October level). We therefore estimate a linear drift
    in log-rate per day jointly with the daily market index and the quarter-end
    ramp (OLS on daily residuals of a distance/equipment/weight baseline),
    subtract it from the target, fit LightGBM on the detrended target and add
    the drift back at prediction time. `detrend=False` gives the plain model.
    """

    def __init__(self, n_estimators=1500, seeds=(0, 1, 2), detrend=True, features=None, params=None):
        self.n_estimators = n_estimators
        self.seeds = seeds
        self.detrend = detrend
        self.features = features or FEATURES
        self.params = {**LGB_PARAMS, **(params or {})}

    # -- trend ----------------------------------------------------------------
    def _fit_trend(self, X, logy):
        base = LogLinearBaseline()
        Xb = base._design(X)[:, :6]   # distance, weight, equipment only
        beta = np.linalg.lstsq(Xb, logy, rcond=None)[0]
        resid = logy - Xb @ beta
        daily = pd.DataFrame({"r": resid, "t": X["t_days"].to_numpy(), "mi": X["mi_day"].to_numpy(),
                              "qe": X["qe_ramp"].to_numpy()}).groupby("t").mean()
        A = np.column_stack([np.ones(len(daily)), daily["mi"], daily["qe"], daily.index.to_numpy()])
        coef = np.linalg.lstsq(A, daily["r"], rcond=None)[0]
        self.slope_per_day_ = float(coef[3])
        self.t_ref_ = float(X["t_days"].max())

    def _trend(self, X):
        if not self.detrend:
            return np.zeros(len(X))
        return self.slope_per_day_ * (X["t_days"].to_numpy() - self.t_ref_)

    # -- fit / predict ---------------------------------------------------------
    def fit(self, X, y, eval_set=None):
        logy = np.log(y)
        if self.detrend:
            self._fit_trend(X, logy)
        target = logy - self._trend(X)
        self.models_ = []
        self.curves_ = []
        for seed in self.seeds:
            params = {**self.params, "seed": seed}
            dtrain = lgb.Dataset(X[self.features], target, categorical_feature=["equipment_code"])
            kwargs = {}
            if eval_set is not None:
                Xv, yv = eval_set
                dval = lgb.Dataset(Xv[self.features], np.log(yv) - self._trend(Xv), reference=dtrain)
                rec = {}
                kwargs = dict(valid_sets=[dval], valid_names=["val"],
                              callbacks=[lgb.record_evaluation(rec)])
                params["metric"] = "l1"
            booster = lgb.train(params, dtrain, num_boost_round=self.n_estimators, **kwargs)
            self.models_.append(booster)
            if eval_set is not None:
                self.curves_.append(rec["val"]["l1"])
        return self

    def predict(self, X):
        logp = np.mean([m.predict(X[self.features]) for m in self.models_], axis=0)
        return np.exp(logp + self._trend(X))

    def feature_importance(self) -> pd.Series:
        imp = np.mean([m.feature_importance("gain") for m in self.models_], axis=0)
        return pd.Series(imp, index=self.features).sort_values(ascending=False) / imp.sum()


class BlendModel:
    """Final model: geometric blend of detrended LightGBM and log-linear OLS.

    LightGBM captures non-linear effects (weight, quote_signal, region,
    distance curvature); the OLS term is a smooth, low-variance anchor that
    extrapolates the market level more gracefully when the market moves away
    from the training window. Weight chosen on the out-of-time folds.
    """

    def __init__(self, n_estimators=390, seeds=(0, 1, 2), w_gbm=0.7):
        self.gbm = DetrendedLGBM(n_estimators=n_estimators, seeds=seeds)
        self.ols = LogLinearBaseline()
        self.w_gbm = w_gbm

    def fit(self, X, y):
        self.gbm.fit(X, y)
        self.ols.fit(X, y)
        return self

    def predict(self, X):
        return np.exp(self.w_gbm * np.log(self.gbm.predict(X)) + (1 - self.w_gbm) * np.log(self.ols.predict(X)))

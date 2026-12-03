"""Forecasting models.

Per-store models take (hist_s, fut_s) for ONE store and return an array of
predictions for the future weeks. The global LightGBM model takes all stores.
"""
import logging
import warnings

import numpy as np
import pandas as pd

from data import FOURIER_COLS, HOLIDAY_COLS

HORIZON = 13
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)


# --------------------------------------------------------------------------- baselines
def seasonal_naive(hist_s, fut_s):
    """Same week last year (364 days earlier), which also aligns moving holidays."""
    y = hist_s.set_index("Date")["Weekly_Sales"]
    last = y.iloc[-1]
    return np.array([y.get(d - pd.Timedelta(days=364), last) for d in fut_s["Date"]])


def seasonal_naive_trend(hist_s, fut_s):
    """Last year's value scaled by the recent year-over-year growth (last 13 weeks)."""
    y = hist_s["Weekly_Sales"].values
    growth = np.clip(y[-13:].mean() / y[-13 - 52:-52].mean(), 0.85, 1.15)
    return seasonal_naive(hist_s, fut_s) * growth


# --------------------------------------------------------------------------- ARIMA
ARIMA_ORDERS = [(1, 0, 0), (1, 0, 1), (0, 1, 1)]


def arima(hist_s, fut_s):
    """Regression with ARIMA errors: Fourier seasonality + holiday dummies as exog.
    Order picked per store by AIC from a small grid."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    scale = hist_s["Weekly_Sales"].mean()
    y = hist_s["Weekly_Sales"].values / scale
    cols = HOLIDAY_COLS + FOURIER_COLS
    X, Xf = hist_s[cols].values, fut_s[cols].values

    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in ARIMA_ORDERS:
            try:
                res = SARIMAX(y, exog=X, order=order,
                              trend="c" if order[1] == 0 else "n",
                              enforce_stationarity=False,
                              enforce_invertibility=False).fit(disp=False, maxiter=100)
                if np.isfinite(res.aic) and (best is None or res.aic < best.aic):
                    best = res
            except Exception:
                continue
        if best is None:
            return seasonal_naive_trend(hist_s, fut_s)
        return np.asarray(best.forecast(steps=len(fut_s), exog=Xf)) * scale


# --------------------------------------------------------------------------- Prophet
def prophet(hist_s, fut_s):
    from prophet import Prophet

    scale = hist_s["Weekly_Sales"].mean()
    d = hist_s[["Date"] + HOLIDAY_COLS].rename(columns={"Date": "ds"})
    d["y"] = hist_s["Weekly_Sales"].values / scale
    m = Prophet(yearly_seasonality=4, weekly_seasonality=False, daily_seasonality=False,
                seasonality_mode="multiplicative", changepoint_prior_scale=0.05,
                uncertainty_samples=0)
    for c in HOLIDAY_COLS:
        m.add_regressor(c, mode="multiplicative", standardize=False)
    m.fit(d)
    fut = fut_s[["Date"] + HOLIDAY_COLS].rename(columns={"Date": "ds"})
    return m.predict(fut)["yhat"].values * scale


PER_STORE = {
    "snaive": seasonal_naive,
    "snaive_trend": seasonal_naive_trend,
    "arima": arima,
    "prophet": prophet,
}


# --------------------------------------------------------------------------- LightGBM
FEATURES = (["h", "r_last", "r_ma4", "r_ma13", "seas", "seas_m1", "seas_p1", "yoy13",
             "log_scale", "weekofyear", "month"] + HOLIDAY_COLS)


def _row(y, cal, T, h):
    """Features for target week t=T+h, using ONLY information up to origin T.
    Everything is expressed relative to the store's trailing-52-week mean."""
    t = T + h
    scale = y[max(0, T - 51):T + 1].mean()   # trailing mean (up to 52 weeks available)

    def g(i):
        return y[i] / scale if 0 <= i <= T else np.nan

    ma13 = y[T - 12:T + 1].mean() / scale
    prev13 = y[T - 12 - 52:T + 1 - 52].mean() / scale if T - 64 >= 0 else np.nan
    c = cal[t]
    row = [h, g(T), y[T - 3:T + 1].mean() / scale, ma13, g(t - 52), g(t - 53), g(t - 51),
           ma13 / prev13 if prev13 == prev13 else np.nan, np.log(scale), c[0], c[1],
           *c[2:]]
    return row, scale


def lightgbm_global(hist: pd.DataFrame, fut: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """One global model for all stores, direct multi-horizon (horizon h is a feature).

    Target = sales / trailing-52-week store mean, so stores of very different sizes
    share one model. Training rows are built from every historical forecast origin.
    """
    import lightgbm as lgb

    cal_cols = ["weekofyear", "month"] + HOLIDAY_COLS
    dates_h = np.sort(hist["Date"].unique())
    dates_f = np.sort(fut["Date"].unique())
    all_dates = np.concatenate([dates_h, dates_f])
    cal_df = (pd.concat([hist, fut])[["Date"] + cal_cols].drop_duplicates("Date")
              .set_index("Date").loc[all_dates])
    cal = cal_df.values.astype(float)
    n = len(dates_h)

    X_rows, y_rows = [], []
    store_series = {s: g.sort_values("Date")["Weekly_Sales"].values for s, g in hist.groupby("Store")}
    for s, y in store_series.items():
        for T in range(12, n - 1):   # from week 13 on, so early holidays are learnable
            for h in range(1, min(HORIZON, n - 1 - T) + 1):
                row, scale = _row(y, cal, T, h)
                X_rows.append(row)
                y_rows.append(y[T + h] / scale)
    X = pd.DataFrame(X_rows, columns=FEATURES)
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                              min_child_samples=20, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
                              n_jobs=1, verbose=-1)
    model.fit(X, np.array(y_rows))

    out = []
    for s, y in store_series.items():
        T = n - 1
        rows, scales = zip(*[_row(np.concatenate([y, np.full(HORIZON, np.nan)]), cal, T, h)
                             for h in range(1, len(dates_f) + 1)])
        pred = model.predict(pd.DataFrame(rows, columns=FEATURES)) * scales[0]
        out.append(pd.DataFrame({"Store": s, "Date": dates_f, "pred": pred}))
    return pd.concat(out, ignore_index=True)

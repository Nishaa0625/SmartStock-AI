"""Evaluate backtest predictions: metrics tables + bootstrap significance.

Primary metric: WAPE = sum|actual - forecast| / sum(actual).  It is volume-weighted
(big stores matter more, as they do in dollars) and stable, unlike MAPE.
Bias = (sum forecast - sum actual) / sum actual  (negative = under-forecasting).
"""
import glob
import os

import numpy as np
import pandas as pd

from data import add_calendar, event_label, load_sales

MODELS = ["snaive", "snaive_trend", "arima", "prophet", "lightgbm"]
ENSEMBLE_PARTS = ["snaive_trend", "arima", "prophet", "lightgbm"]   # fixed in advance
LABELS = {"snaive": "Seasonal naive", "snaive_trend": "Seasonal naive + trend",
          "arima": "ARIMA (+regressors)", "prophet": "Prophet", "lightgbm": "LightGBM (global)",
          "ensemble": "Ensemble (mean of 4)"}


def load_predictions() -> pd.DataFrame:
    parts = [pd.read_csv(f) for f in sorted(glob.glob("outputs/preds_*.csv")) if "ensemble" not in f]
    for d in parts:
        d["Date"] = pd.to_datetime(d["Date"].astype(str).str[:10])
    p = pd.concat(parts, ignore_index=True)
    wide = p.pivot_table(index=["fold", "Store", "Date", "h", "actual"], columns="model", values="pred").reset_index()
    # integrity checks: every model must cover exactly the same store-weeks
    assert not wide[MODELS].isna().any().any(), "models cover different store-weeks (key mismatch)"
    assert len(wide) == p["Store"].nunique() * p["Date"].nunique(), "unexpected number of store-weeks"
    wide["ensemble"] = wide[ENSEMBLE_PARTS].mean(axis=1)
    long = wide.melt(id_vars=["fold", "Store", "Date", "h", "actual"], var_name="model", value_name="pred")

    long["Date"] = pd.to_datetime(long["Date"])
    cal = add_calendar(load_sales()).drop_duplicates("Date")[["Date", "super_bowl", "labor_day", "thanksgiving",
                                                              "xmas_eve_week", "new_year_week"]]
    long = long.merge(cal, on="Date")
    long["event"] = event_label(long)
    tier = load_sales().groupby("Store")["Weekly_Sales"].mean()
    tier = pd.qcut(tier, 3, labels=["small", "medium", "large"])
    long["store_tier"] = long["Store"].map(tier)
    long["err"] = long["pred"] - long["actual"]
    long["abs_err"] = long["err"].abs()
    return long


def metrics(g: pd.DataFrame) -> pd.Series:
    return pd.Series({"WAPE": g["abs_err"].sum() / g["actual"].sum(),
                      "Bias": g["err"].sum() / g["actual"].sum(),
                      "MAE_$": g["abs_err"].mean(),
                      "n": len(g)})


def table(long, by):
    t = long.groupby(["model"] + by).apply(metrics, include_groups=False).reset_index()
    return t


def bootstrap_vs_baseline(long, baseline="snaive_trend", n_boot=2000, seed=0):
    """Paired bootstrap over stores: WAPE(model) - WAPE(baseline), 95% CI."""
    rng = np.random.default_rng(seed)
    per = long.groupby(["model", "Store"]).agg(abs_err=("abs_err", "sum"), actual=("actual", "sum")).reset_index()
    stores = per["Store"].unique()
    rows = []
    for m in [x for x in long["model"].unique() if x != baseline]:
        a = per[per["model"] == m].set_index("Store").loc[stores]
        b = per[per["model"] == baseline].set_index("Store").loc[stores]
        diffs = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(stores), len(stores))
            diffs.append(a["abs_err"].values[idx].sum() / a["actual"].values[idx].sum()
                         - b["abs_err"].values[idx].sum() / b["actual"].values[idx].sum())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        pt = a["abs_err"].sum() / a["actual"].sum() - b["abs_err"].sum() / b["actual"].sum()
        rows.append({"model": m, "WAPE_diff_vs_" + baseline: pt, "ci_low": lo, "ci_high": hi,
                     "significant": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    long = load_predictions()
    long.to_csv("outputs/all_predictions.csv", index=False)
    overall = table(long, [])
    by_fold = table(long, ["fold"])
    by_event = table(long, ["event"])
    long["h_bucket"] = pd.cut(long["h"], [0, 4, 8, 13], labels=["wk 1-4", "wk 5-8", "wk 9-13"])
    by_h = table(long, ["h_bucket"])
    by_tier = table(long, ["store_tier"])
    boot = bootstrap_vs_baseline(long)

    for name, t in [("overall", overall), ("by_fold", by_fold), ("by_event", by_event),
                    ("by_horizon", by_h), ("by_store_tier", by_tier), ("bootstrap", boot)]:
        t.to_csv(f"outputs/metrics_{name}.csv", index=False)

    pd.set_option("display.width", 200)
    print("OVERALL\n", overall.sort_values("WAPE").round(4).to_string(index=False))
    print("\nBY FOLD (WAPE)\n", by_fold.pivot(index="model", columns="fold", values="WAPE").round(4).to_string())
    print("\nBY EVENT (WAPE)\n", by_event.pivot(index="model", columns="event", values="WAPE").round(4).to_string())
    print("\nBY EVENT (Bias)\n", by_event.pivot(index="model", columns="event", values="Bias").round(3).to_string())
    print("\nBY HORIZON (WAPE)\n", by_h.pivot(index="model", columns="h_bucket", values="WAPE").round(4).to_string())
    print("\nBY STORE SIZE (WAPE)\n", by_tier.pivot(index="model", columns="store_tier", values="WAPE").round(4).to_string())
    print("\nBOOTSTRAP vs snaive_trend\n", boot.round(4).to_string(index=False))
    print("\nweeks per event in backtest:", (long[long.model == 'snaive'].groupby('event')['Date'].nunique()).to_dict())

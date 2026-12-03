"""Rolling-origin (expanding window) backtest.

Usage:  python src/backtest.py <model> [fold_index ...]

Each fold trains on all weeks up to an origin and forecasts the NEXT 13 weeks for
all 45 stores, then the origin moves forward. Results are appended to
outputs/preds_<model>.csv so long models can be run one fold at a time.
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd  # noqa: E402

import models  # noqa: E402
from data import add_calendar, load_sales  # noqa: E402

HORIZON = 13
ORIGINS = [78, 91, 104, 117, 130]   # number of training weeks per fold (143 weeks total)


def run_fold(df, dates, fold, model):
    n = ORIGINS[fold]
    train_dates, test_dates = dates[:n], dates[n:n + HORIZON]
    hist = df[df["Date"].isin(train_dates)]
    fut = df[df["Date"].isin(test_dates)]

    if model == "lightgbm":
        pred = models.lightgbm_global(hist, fut)
    else:
        fn = models.PER_STORE[model]
        parts = []
        for s, fs in fut.groupby("Store"):
            hs = hist[hist["Store"] == s].sort_values("Date")
            fs = fs.sort_values("Date")
            parts.append(pd.DataFrame({"Store": s, "Date": fs["Date"].values,
                                       "pred": fn(hs, fs)}))
        pred = pd.concat(parts, ignore_index=True)

    out = fut[["Store", "Date", "Weekly_Sales"]].merge(pred, on=["Store", "Date"])
    out["h"] = out.groupby("Store").cumcount() + 1
    out["fold"], out["model"] = fold, model
    return out.rename(columns={"Weekly_Sales": "actual"})


if __name__ == "__main__":
    model = sys.argv[1]
    folds = [int(f) for f in sys.argv[2:]] or list(range(len(ORIGINS)))
    df = add_calendar(load_sales())
    dates = sorted(df["Date"].unique())
    path = f"outputs/preds_{model}.csv"
    existing = (pd.read_csv(path, parse_dates=["Date"]) if os.path.exists(path)
                else pd.DataFrame())

    for f in folds:
        t0 = time.time()
        res = run_fold(df, dates, f, model)
        if len(existing):
            existing = existing[existing["fold"] != f]
        existing = pd.concat([existing, res], ignore_index=True)
        existing.sort_values(["fold", "Store", "h"]).to_csv(path, index=False)
        wape = (res["actual"] - res["pred"]).abs().sum() / res["actual"].sum()
        print(f"{model:13s} fold {f}  WAPE {wape:6.2%}  ({time.time() - t0:5.1f}s)", flush=True)

"""From forecast to decision: a newsvendor-style inventory simulation.

For every store-week we choose an order-up-to level  Q = forecast x (1 + buffer).
The buffer is the empirical quantile of past relative forecast errors, calibrated
ONLY on earlier folds (no look-ahead), so each model gets the safety stock its own
historical accuracy justifies. Better forecast -> smaller buffer -> less excess stock
at the same service level.

Costs (per $ of retail sales value; ASSUMPTIONS, change them in COSTS):
  underage  = margin lost + goodwill on every $ of demand we could not serve
  overage   = holding / markdown / spoilage cost on every $ of unsold stock
Optimal service level (critical ratio) = underage / (underage + overage).

Caveat: we only observe SALES, which is demand censored by stock-outs, so true
demand is a bit higher than what is modelled here.
"""
import numpy as np
import pandas as pd

COSTS = {"underage": 0.25, "overage": 0.10}
MODELS = ["snaive", "snaive_trend", "arima", "prophet", "lightgbm", "ensemble"]


def simulate(long: pd.DataFrame, underage: float, overage: float) -> pd.DataFrame:
    tau = underage / (underage + overage)
    rows = []
    for m in MODELS:
        d = long[long["model"] == m].copy()
        d["rel_err"] = d["actual"] / d["pred"] - 1            # >0 means we under-forecast
        for fold in sorted(d["fold"].unique())[1:]:             # fold 0 only used to calibrate
            past = d[d["fold"] < fold]
            buffer = np.quantile(past["rel_err"], tau)
            cur = d[d["fold"] == fold]
            order = np.maximum(cur["pred"] * (1 + buffer), 0)
            unmet = np.maximum(cur["actual"] - order, 0)
            excess = np.maximum(order - cur["actual"], 0)
            rows.append({"model": m, "fold": fold, "buffer": buffer,
                         "demand": cur["actual"].sum(), "unmet": unmet.sum(), "excess": excess.sum(),
                         "cost": underage * unmet.sum() + overage * excess.sum()})
    r = pd.DataFrame(rows)
    out = r.groupby("model").agg(demand=("demand", "sum"), unmet=("unmet", "sum"), excess=("excess", "sum"),
                                 cost=("cost", "sum"), avg_buffer=("buffer", "mean")).reset_index()
    out["fill_rate"] = 1 - out["unmet"] / out["demand"]
    out["excess_pct_demand"] = out["excess"] / out["demand"]
    out["cost_pct_sales"] = out["cost"] / out["demand"]
    base = out.loc[out["model"] == "snaive", "cost"].iloc[0]
    out["saving_vs_snaive"] = 1 - out["cost"] / base
    out["critical_ratio"] = tau
    return out.sort_values("cost").reset_index(drop=True)


if __name__ == "__main__":
    long = pd.read_csv("outputs/all_predictions.csv", parse_dates=["Date"])
    main = simulate(long, **COSTS)
    main.to_csv("outputs/inventory_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"BASE CASE  underage={COSTS['underage']}  overage={COSTS['overage']}  "
          f"critical ratio={main['critical_ratio'].iloc[0]:.2f}  (folds 1-4 = 52 weeks, 45 stores)")
    show = main[["model", "cost_pct_sales", "fill_rate", "excess_pct_demand", "avg_buffer", "saving_vs_snaive"]]
    print(show.round(4).to_string(index=False))

    sens = []
    for over in (0.05, 0.10, 0.20, 0.40):
        s = simulate(long, COSTS["underage"], over)
        s["overage"] = over
        sens.append(s)
    sens = pd.concat(sens)
    sens.to_csv("outputs/inventory_sensitivity.csv", index=False)
    print("\nSENSITIVITY: cost as % of sales, by overage cost rate")
    print(sens.pivot(index="model", columns="overage", values="cost_pct_sales").round(4).to_string())
    print("\nSENSITIVITY: rank (1 = cheapest)")
    print(sens.assign(rank=sens.groupby("overage")["cost"].rank()).pivot(index="model", columns="overage",
                                                                         values="rank").astype(int).to_string())

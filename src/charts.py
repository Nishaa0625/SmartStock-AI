"""Report figures. Each chart title states the takeaway."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import add_calendar, load_sales

COL = {"snaive": "#9aa0a6", "snaive_trend": "#1a73e8", "arima": "#d93025", "prophet": "#f9ab00",
       "lightgbm": "#188038", "ensemble": "#7b1fa2"}
NAME = {"snaive": "Seasonal naive", "snaive_trend": "Seasonal naive + trend", "arima": "ARIMA",
        "prophet": "Prophet", "lightgbm": "LightGBM", "ensemble": "Ensemble (mean of 4)"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 150,
                     "axes.grid": True, "grid.alpha": 0.25})
OUT = "outputs/"


def fig_eda():
    df = add_calendar(load_sales())
    df["idx"] = df["Weekly_Sales"] / df.groupby("Store")["Weekly_Sales"].transform("mean")
    w = df.groupby("Date").agg(idx=("idx", "mean"), flag=("Holiday_Flag", "max"),
                               xmas=("xmas_eve_week", "max")).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(w["Date"], w["idx"], color="#444", lw=1.5)
    f = w[w["flag"] == 1]
    ax.scatter(f["Date"], f["idx"], color="#d93025", zorder=3, s=40, label="Weeks marked as holiday in the dataset")
    x = w[w["xmas"] == 1]
    ax.scatter(x["Date"], x["idx"], color="#f9ab00", zorder=3, s=70, marker="D",
               label="Week before Christmas (NOT flagged)")
    ax.axhline(1, color="#999", lw=0.8, ls="--")
    ax.set_ylabel("Sales vs store average (1.0 = normal)")
    ax.set_title("Seasonality is dominated by Thanksgiving and the week before Christmas;\n"
                 "the dataset's own holiday flag misses the biggest peak")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.98))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout(); fig.savefig(OUT + "fig1_seasonality.png"); plt.close(fig)


def fig_model_comparison(long):
    order = ["snaive_trend", "ensemble", "lightgbm", "snaive", "prophet", "arima"]
    wape = long.groupby("model").apply(lambda g: g["abs_err"].sum() / g["actual"].sum(), include_groups=False)
    long = long.assign(hb=pd.cut(long["h"], [0, 4, 8, 13], labels=["Weeks 1-4", "Weeks 5-8", "Weeks 9-13"]))
    byh = long.groupby(["model", "hb"], observed=True).apply(lambda g: g["abs_err"].sum() / g["actual"].sum(),
                                                             include_groups=False).unstack()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.1, 1]})
    bars = ax[0].barh([NAME[m] for m in order][::-1], [wape[m] * 100 for m in order][::-1],
                      color=[COL[m] for m in order][::-1])
    for b, m in zip(bars, order[::-1]):
        ax[0].text(b.get_width() + 0.08, b.get_y() + b.get_height() / 2, f"{wape[m]:.2%}", va="center")
    ax[0].set_xlabel("WAPE, % (lower is better)"); ax[0].set_xlim(0, wape.max() * 100 * 1.18)
    ax[0].set_title("A simple baseline is hard to beat")
    ax[0].grid(axis="y", alpha=0)
    for m in order:
        ax[1].plot(byh.columns.astype(str), byh.loc[m] * 100, marker="o", color=COL[m], label=NAME[m], lw=2)
    ax[1].set_ylabel("WAPE, %"); ax[1].set_title("Error generally rises with forecast horizon")
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT + "fig2_model_comparison.png"); plt.close(fig)


def fig_event_heatmap(long):
    ev = ["regular", "Super Bowl", "Labor Day", "Thanksgiving", "Pre-Christmas", "Post-Christmas"]
    models = ["snaive_trend", "ensemble", "lightgbm", "snaive", "prophet", "arima"]
    t = (long.groupby(["model", "event"]).apply(lambda g: g["abs_err"].sum() / g["actual"].sum(), include_groups=False)
         .unstack().loc[models, ev]) * 100
    n = long[long["model"] == "snaive"].groupby("event")["Date"].nunique()
    fig, ax = plt.subplots(figsize=(10.5, 4))
    im = ax.imshow(t.values, cmap="YlOrRd", aspect="auto", vmin=2, vmax=14)
    ax.set_xticks(range(len(ev)), [f"{e.replace('-', '-' + chr(10))}\n({n[e]} wk{'s' if n[e] > 1 else ''})" for e in ev], fontsize=9)
    ax.set_yticks(range(len(models)), [NAME[m] for m in models])
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.values[i, j]:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if t.values[i, j] > 9 else "black")
    ax.grid(False)
    ax.set_title("Christmas-season weeks are the hardest for most models; LightGBM also misses Thanksgiving\n"
                 "(WAPE %, by week type; each holiday appears only 1-2 times in the backtest, so read with care)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="WAPE %")
    fig.tight_layout(); fig.savefig(OUT + "fig3_error_by_event.png"); plt.close(fig)


def fig_backtest_examples(long):
    sales = load_sales().groupby("Store")["Weekly_Sales"].mean()
    stores = [sales.idxmax(), int(sales.sub(sales.median()).abs().idxmin()), sales.idxmin()]
    labels = ["largest store", "median store", "smallest store"]
    cal = add_calendar(load_sales()).drop_duplicates("Date")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, s, lab in zip(axes, stores, labels):
        a = long[(long["model"] == "snaive") & (long["Store"] == s)].sort_values("Date")
        ax.plot(a["Date"], a["actual"] / 1e6, color="black", lw=2, label="Actual")
        for m in ["snaive_trend", "lightgbm", "ensemble"]:
            d = long[(long["model"] == m) & (long["Store"] == s)].sort_values("Date")
            ax.plot(d["Date"], d["pred"] / 1e6, color=COL[m], lw=1.3, label=NAME[m], alpha=0.9)
        for _, r in cal[cal["Date"].isin(a["Date"]) & ((cal["Holiday_Flag"] == 1) | (cal["xmas_eve_week"] == 1))].iterrows():
            ax.axvspan(r["Date"] - pd.Timedelta(days=3), r["Date"] + pd.Timedelta(days=3), color="#f9ab00", alpha=0.18)
        for f in sorted(long["fold"].unique())[1:]:
            ax.axvline(a[a["fold"] == f]["Date"].min() - pd.Timedelta(days=3), color="#bbb", lw=0.8, ls=":")
        ax.set_ylabel("$M per week"); ax.set_title(f"Store {s} ({lab})", loc="left", fontsize=10)
    axes[0].legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    axes[0].set_title("Backtest: forecasts vs actuals (13-week-ahead, re-forecast every quarter; shaded = holiday weeks)\n"
                      f"Store {stores[0]} (largest store)", loc="left", fontsize=10, fontweight="bold")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout(); fig.savefig(OUT + "fig4_backtest_examples.png"); plt.close(fig)


def fig_inventory():
    r = pd.read_csv(OUT + "inventory_results.csv").set_index("model")
    s = pd.read_csv(OUT + "inventory_sensitivity.csv")
    order = ["snaive_trend", "ensemble", "snaive", "lightgbm", "prophet", "arima"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bars = ax[0].barh([NAME[m] for m in order][::-1], [r.loc[m, "cost_pct_sales"] * 100 for m in order][::-1],
                      color=[COL[m] for m in order][::-1])
    for b, m in zip(bars, order[::-1]):
        ax[0].text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2,
                   f"{r.loc[m, 'cost_pct_sales']:.2%}  " + ("(baseline)" if m == "snaive" else f"({abs(r.loc[m, 'saving_vs_snaive']):.0%} " + ("cheaper" if r.loc[m, "saving_vs_snaive"] > 0 else "costlier") + ")"), va="center", fontsize=8)
    ax[0].set_xlim(0, r["cost_pct_sales"].max() * 100 * 1.6)
    ax[0].set_xlabel("Inventory cost, % of sales"); ax[0].grid(axis="y", alpha=0)
    ax[0].set_title("Better forecasts lower stock-out + overstock cost")
    for m in order:
        d = s[s["model"] == m].sort_values("overage")
        ax[1].plot(d["overage"] * 100, d["cost_pct_sales"] * 100, marker="o", color=COL[m], label=NAME[m], lw=2)
    ax[1].set_xlabel("Overstock cost assumption, % of excess stock value")
    ax[1].set_ylabel("Inventory cost, % of sales")
    ax[1].set_title("Ranking is largely stable across cost assumptions")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT + "fig5_inventory_cost.png"); plt.close(fig)


if __name__ == "__main__":
    long = pd.read_csv(OUT + "all_predictions.csv", parse_dates=["Date"])
    fig_eda(); fig_model_comparison(long); fig_event_heatmap(long)
    fig_backtest_examples(long); fig_inventory()
    print("charts written")

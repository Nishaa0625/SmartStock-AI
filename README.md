# Weekly Sales Forecasting for Inventory Planning (Walmart, 45 stores)

**Business question:** *How much stock should each store hold over the next quarter, and which forecasting method gives the cheapest inventory decisions?*

I compare classical statistical models (ARIMA, Prophet), a machine-learning model (LightGBM) and two simple baselines on 13-week-ahead store-level forecasts, then translate each model's forecast errors into **stock-out and overstock cost** with a newsvendor simulation.

## Headline findings

1. **A simple baseline won.** "Same week last year, scaled by recent growth" had the lowest error (**4.45% WAPE**). The 4-model ensemble (4.59%) was statistically tied with it; LightGBM (4.89%), Prophet (5.87%) and ARIMA (7.49%) were significantly worse in this setup.
2. **Holidays drive the error, and the dataset's own holiday flag is misleading.** The week *before* Christmas is the biggest sales peak (about 1.6x a normal week) but is **not flagged**; the flagged "Christmas" week sells *below* average. Building my own calendar features was necessary.
3. **LightGBM over-forecasts holiday peaks** (Thanksgiving: +7.6% bias, 9.8% WAPE vs 3.5-4.0% for most others), probably because it has only 1-2 examples of each holiday to learn from.
4. **Forecast quality has a dollar value.** With assumed costs (lost margin 25%, overstock 10%), the best forecast cuts inventory cost about **6.5% vs plain seasonal naive, roughly $1.3M over 52 weeks across 45 stores (about $2.5B sales)**. Rankings barely change when I vary the cost assumptions.
5. **Recommendation:** use the trend-adjusted seasonal baseline (or the ensemble) for routine planning, add manual review for Christmas-season weeks, and revisit ML models once more years of history exist.

![Model comparison](outputs/fig2_model_comparison.png)

## Data

Walmart weekly sales, 45 stores, 143 weeks (2010-02-05 to 2012-10-26), 6,435 rows, no gaps or missing values. Originally from the Kaggle "Walmart Recruiting" competition; downloaded here from a public GitHub mirror (`run_all.sh` fetches it).

Temperature, fuel price, CPI and unemployment are in the file but **deliberately not used**: they are unknown for future weeks, so a model that needs them could not produce a real forecast.

![Seasonality](outputs/fig1_seasonality.png)

## Method

| Model | Description |
|---|---|
| Seasonal naive | Sales in the same week last year (364 days earlier) |
| Seasonal naive + trend | Last year's value x year-over-year growth of the last 13 weeks |
| ARIMA (+regressors) | Per store; Fourier seasonality and holiday dummies as regressors; order chosen by AIC from 3 candidates |
| Prophet | Per store; yearly seasonality plus holiday regressors, multiplicative |
| LightGBM | One **global** model for all stores; direct multi-horizon (horizon is a feature); target is sales relative to the store's trailing-52-week mean; only features known in advance |
| Ensemble | Plain average of the four above (defined before seeing results) |

**Backtesting:** rolling-origin, expanding window. 5 folds; each trains on all data up to an origin (78, 91, 104, 117, 130 weeks) and forecasts the next 13 weeks for all 45 stores. That is 2,925 store-week forecasts per model, covering Labor Day (x2), Thanksgiving, Christmas, and the Super Bowl.

**Metric:** WAPE = sum|error| / sum(actual): volume-weighted, so big stores count more, as they do in dollars. Also reported: bias (negative = under-forecast). Significance: paired bootstrap over stores (2,000 resamples).

| Model | WAPE | Bias | Difference vs best (95% CI) |
|---|---|---|---|
| Seasonal naive + trend | **4.45%** | -0.4% | reference |
| Ensemble (mean of 4) | 4.59% | -1.3% | +0.14 pp [-0.03, +0.29], not significant |
| LightGBM | 4.89% | -0.3% | +0.44 pp [+0.16, +0.71] |
| Seasonal naive | 5.61% | -2.2% | +1.16 pp [+0.62, +1.73] |
| Prophet | 5.87% | -1.4% | +1.42 pp [+1.22, +1.64] |
| ARIMA | 7.49% | -3.1% | +3.04 pp [+2.52, +3.60] |

## Error analysis

![Error by event](outputs/fig3_error_by_event.png)

- **Regular weeks (59 of 65):** trend-adjusted baseline 4.3%, ensemble 4.4%, LightGBM 4.5%; the gaps between the top three are small.
- **The week after Christmas is hardest** for most models (10-13% WAPE) and every model under-forecasts it (bias between about -8% and -12%). *Hypothesis, not tested:* Christmas fell on a different weekday in 2010 and 2011, so "same week last year" lines up poorly.
- **LightGBM** is accurate in regular weeks and the first month of the horizon (3.7% for weeks 1-4) but overshoots Thanksgiving and pre-Christmas.
- **Horizon:** error generally rises with distance (best model: 3.5% for weeks 1-4, 5.2% for weeks 9-13).

![Backtest examples](outputs/fig4_backtest_examples.png)

## From forecast to decision: inventory simulation

For each store-week, order-up-to level = forecast x (1 + buffer). The buffer is the empirical quantile of that model's *past* relative errors (calibrated only on earlier folds, so no look-ahead), set by the cost ratio: underage 25% of lost sales vs overage 10% of excess stock gives a 71% target service level. Evaluated on folds 1-4 (52 weeks).

| Model | Inventory cost (% of sales) | vs seasonal naive |
|---|---|---|
| Seasonal naive + trend | 0.73% | 6.5% cheaper |
| Ensemble | 0.74% | 6.1% cheaper |
| Seasonal naive | 0.78% | baseline |
| LightGBM | 0.81% | 2.7% costlier |
| Prophet | 0.99% | 27% costlier |
| ARIMA | 1.13% | 44% costlier |

![Inventory cost](outputs/fig5_inventory_cost.png)

## Limitations (please read)

- **Short history, few holidays.** 2.8 years means each holiday appears only 1-2 times in the backtest. Conclusions about holiday behaviour are suggestive, not conclusive. Longer data could change the ML-vs-baseline ranking.
- **Light configuration for every model.** No heavy hyperparameter tuning anywhere. "The baseline won" applies to this setup, not to forecasting in general.
- **Store-level totals, and sales is not demand.** Real inventory decisions are made per product (SKU), and sales understate demand when items sell out. The dollar savings are an illustration of the method with assumed costs, not a business case.
- **Cost assumptions are mine** (`COSTS` in `src/inventory.py`). Replace them with real margins and holding costs.
- **Mild selection effect on LightGBM.** After seeing its weak Thanksgiving/Christmas fold I fixed a training-window issue (see below). The fix was principled, but it was prompted by test results.
- **No transformer model.** I did not include a deep-learning forecaster: the sandbox could not install PyTorch, and with 45 series x 143 weeks a from-scratch transformer is unlikely to compete anyway. See next steps.

## Process notes: what went wrong along the way

1. **LightGBM was blind to early holidays.** My first training-row builder required 52 weeks of history, so Thanksgiving/Christmas 2010 never appeared as a training target. Fold-1 WAPE was 8.96%; allowing earlier origins (seasonal lags become missing values) brought it to 6.95%.
2. **A silent join bug.** Mixed date formats in two result files made rows fail to match across models, producing a plausible-looking but wrong table (an ensemble worse than all its members, which is mathematically impossible). Caught by sanity-checking, fixed at the root, and guarded with assertions in `evaluate.py`.

## Reproduce

```bash
pip install -r requirements.txt
./run_all.sh        # about 4 min on one CPU core; results are deterministic
```

```
src/data.py        loading + calendar features
src/models.py      all forecasting models
src/backtest.py    rolling-origin backtest (python src/backtest.py <model> [fold ...])
src/evaluate.py    metrics tables + bootstrap test
src/inventory.py   newsvendor cost simulation + sensitivity
src/charts.py      figures
outputs/           predictions, metric tables, figures
```

## Next steps

- Add a **pretrained time-series foundation model** (for example Chronos) as a zero-shot comparison, and a PatchTST-style transformer, run locally with PyTorch.
- Move to **SKU- or department-level** forecasts (the Kaggle competition data has departments) with hierarchical reconciliation.
- Quantile / probabilistic forecasts (LightGBM quantile loss, conformal intervals) instead of the empirical buffer.
- Build a **Power BI / Streamlit dashboard**: actual vs forecast with intervals, plus a "what stock to order" table per store.
- Tune hyperparameters with time-series cross-validation, and re-test with more history.

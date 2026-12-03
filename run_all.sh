#!/usr/bin/env bash
# Reproduce everything (about 4 minutes on a single CPU core).
set -e
mkdir -p data outputs
[ -f data/walmart_sales.csv ] || curl -sL -o data/walmart_sales.csv \
  "https://raw.githubusercontent.com/SayamAlt/Walmart-Weekly-Sales-Prediction-using-Machine-Learning/main/walmart-sales-dataset-of-45stores.csv"
rm -f outputs/preds_*.csv
for m in snaive snaive_trend lightgbm arima prophet; do python3 src/backtest.py "$m"; done
python3 src/evaluate.py
python3 src/inventory.py
python3 src/charts.py

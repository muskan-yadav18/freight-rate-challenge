# Freight Rate Prediction Challenge

## Run
```bash
python -m pip install -r requirements.txt
python train.py          # time-based validation, final fit, writes validation_predictions.csv + fills December inputs
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
Data lives in `data/` (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`).

## Approach
- **Target:** `log(posted_rate)`, loss = absolute error (median-optimal, robust to the ~1.4% extreme-rate outliers); predictions are exponentiated back to dollars.
- **Model:** average of 3 `HistGradientBoostingRegressor`s (15/31/63 leaves).
- **Features:** distance, log distance, |weight| (negative weights treated as sign errors; missing left to the model), equipment, pickup/delivery city (categorical), city coordinates, day of week, day index `t`.
- **Excluded:** `market_index` and `quote_signal` — no gain in time-based validation, and they are not available for the December chart inputs, so one model serves both outputs.
- **Data handling:** 300 negative weights → absolute value; 300 missing weights and 374 missing `market_index` handled natively / unused.

## Validation (train on the past, test on the next month)
| Test month | MAE ($) | MAPE | Median APE |
|---|---|---|---|
| Jul | 159.3 | 6.83% | 4.35% |
| Aug | 88.4 | 4.22% | 1.44% |
| Sep | 104.5 | 4.31% | 1.81% |
| Oct | 113.2 | 5.42% | 1.90% |
| **Mean** | **116.4** | **5.19%** | |

A random split would leak the market regime across time, so all validation is forward-in-time (the real task predicts Nov–Dec from Jan–Oct).

## Assumptions / limits
- Day index `t` lets the model track the market level; beyond Oct 31 trees hold the latest observed level, so Nov/Dec are forecast at roughly the Sep–Oct level (validation `market_index` in Nov/Dec, ~0.92, is similar to Sep–Oct).
- The December chart therefore shows only a small weekly pattern (~$835–849), not a seasonal move.
- Heavy-tailed rate outliers dominate RMSE (~$600+) and cannot be predicted from the features.

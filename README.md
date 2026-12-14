# Freight Rate Prediction — ML Engineer Assessment

Predicts `posted_rate` for truckload freight. Trained on Jan–Oct 2025 loads (`data/train_test.csv`) and used to predict the 12,000 Nov–Dec 2025 loads in `data/validation.csv`.

**Final model:** a blend of LightGBM and a log-linear regression on `log(rate)` (geometric weights 0.7 / 0.3). The LightGBM part has the linear time trend removed before training and added back at prediction time. Quarter-end features are encoded explicitly.
**Out-of-time backtest (3 folds, 2-month horizon):** MAE ≈ $43, MAPE ≈ 1.8% on clean loads.

## Submission contents

| Requirement | Where |
|---|---|
| Solution code | `src/` (cleaning, features, model, validation, training) |
| Dependencies | `requirements.txt` |
| Run instructions | this README, sections *Setup* and *Run* |
| `validation_predictions.csv` (`load_id,predicted_rate`, 12,000 rows) | [`validation_predictions.csv`](validation_predictions.csv) |
| Report: validation and split approach, plus the fixed December chart | [`Freight_Rate_Report.pdf`](Freight_Rate_Report.pdf) / [`Freight_Rate_Report.docx`](Freight_Rate_Report.docx) |
| December chart produced by the provided `score.py` | [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Python 3.10+ is required. The raw assessment files are not committed. Copy the provided files into `data/` using these names:
`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`. The filled `december_chart_inputs.csv` is already in `data/`, and `train.py` overwrites it on each run.

## Run

```bash
python src/validate.py        # out-of-time backtest, model comparison, picks boosting rounds  (~1 min)
python src/train.py           # final fit -> validation_predictions.csv + fills data/december_chart_inputs.csv
python src/report_figures.py  # EDA / validation figures and permutation importance for the report
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`score.py` is the provided scorer and is unchanged. It validates both files and writes `scorer_results/candidate_december.png`.

## Repository layout

| Path | Purpose |
|---|---|
| `src/features.py` | Data cleaning (outliers, weight sign errors, missing values) and feature engineering |
| `src/model.py` | Baselines, detrended LightGBM, final blend |
| `src/validate.py` | Rolling-origin out-of-time backtest, random K-fold comparison, unseen-city test |
| `src/train.py` | Final training, validation predictions, December chart inputs |
| `src/report_figures.py` | Figures and permutation importance used in the report |
| `validation_predictions.csv` | Submission file (`load_id,predicted_rate`, 12,000 rows) |
| `Freight_Rate_Report.pdf` / `.docx` | Written report |
| `reports/` | Backtest tables, metrics JSON, figures |
| `scorer_results/candidate_december.png` | Fixed December chart produced by `score.py` |

## Approach in brief

**Data quality**
- 677 rows (1.41%) have `posted_rate` off by a factor of 0.17–0.33× or 2–5.3×. The residual distribution is bimodal with a clean gap, so these rows are flagged and removed from training.
- 437 rows have negative weights (292 in train, 145 in validation). These are sign-entry errors, so the absolute value is used.
- Weight is missing in 465 rows. LightGBM handles these natively, and a flag marks them.
- `market_index` is missing in 623 rows. These are imputed with that day's mean, because the index is a daily market level with only ±0.025 load-level noise.
- 8 cities in validation never appear in training (12% of validation loads). City names are therefore not used as features; geography enters through lat/lon only.

**Split**
- The prediction set lies strictly after the training data, so model selection uses three rolling-origin, out-of-time folds with the same 2-month horizon:
  - Jan–Apr → May–Jun
  - Jan–Jun → Jul–Aug
  - Jan–Aug → Sep–Oct
- A random 5-fold split is reported only to show how optimistic it is.

**Key signals**
- Distance and equipment explain most of the rate.
- Weight adds about +8% from 10k to 45k lb.
- Region adds about ±3%: Texas/Oklahoma origins and destinations are higher, the Northeast lower.
- The daily market index explains the weekly cycle and the spring peak.
- A quarter-end ramp lifts rates by up to +4% across March, June and September, then resets on the 1st.
- A drift of about +7%/yr remains on top of these.

**Why detrend and encode quarter-ends:** trees cannot extrapolate. Without these two changes, Nov–Dec predictions would be frozen at late-October levels and would miss December's quarter-end ramp. On the Sep–Oct fold, MAE drops from $99 to $36.

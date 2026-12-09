# Day-Ahead Electricity Consumption Forecasting in Türkiye

A comparative study of task-specific gradient-boosted tree models and zero-shot time-series foundation models using hourly electricity consumption from the EPİAŞ Transparency Platform.

The study evaluates seven forecasting methods during 2025–2026, with particular attention to moving religious holidays: Eid al-Fitr (Ramazan Bayramı) and Eid al-Adha (Kurban Bayramı).

## 1. Research questions

- **RQ1:** Can zero-shot Chronos models outperform tuned XGBoost and LightGBM in day-ahead electricity consumption forecasting?
- **RQ2:** Does providing known calendar and holiday covariates improve Chronos-2 compared with its univariate variant?
- **RQ3:** Which models best capture the changes in electricity consumption during moving religious holidays and their eves?
- **RQ4:** How much do the forecasting models improve upon simple historical baselines?

## 2. Dataset and preprocessing

Hourly nationwide electricity consumption (MWh) was obtained from the [EPİAŞ Transparency Platform](https://seffaflik.epias.com.tr), covering 2021–2026. The 2026 export is incomplete at the end of the year.

The preprocessing script reads annual CSV exports, converts Turkish-formatted numbers (e.g., `34.416,38` to `34416.38` MWh), combines the date and time fields into an hourly timestamp, and constructs calendar features. It checks for invalid consumption values, missing hours, duplicate timestamps and inconsistent year boundaries. Consumption values are not smoothed or normalized during preprocessing. Timestamps are interpreted in Türkiye's local time.

### Chronological split

| Stage | Period | Hourly observations |
|---|---|---:|
| Candidate model fitting | 2021–2023 | 25,944 usable rows |
| Hyperparameter validation | 2024 | 8,784 |
| Final model refit | 2021–2024 | 34,728 usable rows |
| Test, year 1 | 2025-01-01 – 2025-12-31 | 8,760 |
| Test, year 2 | 2026-01-01 – 2026-12-08 | 8,208 |
| **Combined test set** | **2025-01-01 – 2026-12-08** | **16,968** |

The original four-year training period contains 35,064 hourly observations. The first 336 hours are used to initialize lag features, leaving 34,728 usable training rows. Only complete 24-hour days are evaluated; the final incomplete day of the 2026 export is excluded.

Hyperparameters are selected using 2024 validation data, not the 2025–2026 test errors. The final supervised models are subsequently fitted once on 2021–2024 and kept fixed during testing.

### Calendar features

| Feature | Description |
|---|---|
| `hour` | Hour of the day, 0–23 |
| `is_weekend` | Saturday or Sunday |
| `is_public_holiday` | Fixed-date public holidays, religious holidays and designated half-day holiday periods |
| `is_ramadan` | The three days of Eid al-Fitr; not the entire fasting month |
| `is_kurban` | The four days of Eid al-Adha |
| `is_arife` | The full calendar day preceding either religious holiday |

The public-holiday indicator includes religious holiday eves from 13:00 onward and 28 October from 13:00 onward. The separate eve indicator covers the entire religious holiday eve. Fixed full-day public holidays are 1 January, 23 April, 1 May, 19 May, 15 July, 30 August and 29 October.

Holiday dates are encoded separately for each year according to the Turkish religious calendar. No temperature, electricity price/tariff, administrative-leave, earthquake-specific or COVID-specific features are used. Exceptional historical periods remain in the training data rather than being removed.

## 3. Forecasting protocol

The experiment uses **rolling-origin, 24-hour-ahead forecasting**, rather than a single forecast for an entire week or year.

| Setting | Value |
|---|---|
| Forecast frequency | Once per day |
| Forecast origin | 00:00 local time |
| Forecast horizon | 24 consecutive hourly values |
| Number of complete test days | 707 |
| Total forecasts per method | 16,968 |
| Supervised model retraining during testing | None |
| Chronos fine-tuning | None |
| Chronos context length | 8,192 hours (341 days and 8 hours) |
| Point forecast quantile for Chronos | 0.5 (median) |

At each origin, every method may use only the actual consumption known before that origin, together with its permitted calendar information. The real consumption through the preceding day at 23:00 is available; none of the actual consumption values for the forecast day are provided as inputs. After the day has elapsed, its observations become available for the next day's forecast.

For example, at 00:00 on 30 March 2025, all methods forecast the 24 hours of 30 March. On 31 March, the next forecasts may use the now-observed values from 30 March. This evaluates operational day-ahead prediction, not the ability to predict an entire holiday from a single origin before it begins.

The first test day uses historical observations from 2024. During the rest of the test period, recent observed test history may be used as input but never to refit the supervised model weights. All seven methods are compared on the same hourly timestamps. The evaluation does not require forecasting future weather or other unknown exogenous variables.

## 4. Models

| Method | Task-specific fitting | Past consumption inputs | Future holiday covariates |
|---|---|---|---|
| XGBoost | 2021–2024, after validation | 24/48/168/336-hour lags | Yes |
| LightGBM | 2021–2024, after validation | 24/48/168/336-hour lags | Yes |
| Chronos-2 (Covariates) | None (zero-shot) | Most recent 8,192 hours | Yes |
| Chronos-2 (Univariate) | None (zero-shot) | Most recent 8,192 hours | No |
| Chronos-3 (Covariates) | None (zero-shot) | Most recent 8,192 hours | Yes |
| Naive-24 | None | Same hour of preceding day | No |
| 4-Year Historical Average | Historical mean only | 2021–2024 calendar-aligned observations | No |

### 4.1. XGBoost and LightGBM

Both models use the same ten input features: the six calendar features from Section 2 and four consumption lags.

| Lag feature | Definition |
|---|---|
| `lag_24` | Consumption at the same hour of the previous day |
| `lag_48` | Consumption at the same hour two days earlier |
| `lag_168` | Consumption at the same hour one week earlier |
| `lag_336` | Consumption at the same hour two weeks earlier |

Each model is a single regression model shared across all 24 target hours. Its target is the original hourly consumption in MWh (no target normalization). The model takes four selected lag observations per target hour, not a dense 336-hour sequence. Because every lag is at least 24 hours, all lagged consumption inputs for every hour of a forecast day are available before midnight at the start of that day.

#### Hyperparameter selection and final training

1. Generate hyperparameter candidates and fit each candidate on 2021–2023.
2. Evaluate the candidates on chronological 2024 validation observations.
3. Select the parameter combination with the lowest validation MAE.
4. Retain the best candidate during the search and record the trial metrics.
5. Refit a new model with the selected hyperparameters on all of 2021–2024.
6. Save the final fitted model and evaluate it on 2025–2026 without retraining.

Candidate parameters and validation errors are saved to per-model validation CSV files. The configured random seed is 51 and the training configuration uses four CPU worker threads.

#### Selected hyperparameters

| Parameter | XGBoost | LightGBM |
|---|---:|---:|
| `n_estimators` | 1000 | 500 |
| `learning_rate` | 0.05 | 0.10 |
| `max_depth` | 7 | 7 |
| `num_leaves` | — | 63 |
| `min_child_weight` | 5 | — |
| `min_child_samples` | — | 20 |
| `subsample` | 0.8 | 1.0 |
| `colsample_bytree` | 0.8 | 0.8 |
| `reg_alpha` (L1) | 0.1 | 1 |
| `reg_lambda` (L2) | 10 | 10 |

#### Recorded training performance

| Model | Best validation MAE (MWh) | Final training MAE (MWh) | Final refit time (s) |
|---|---:|---:|---:|
| XGBoost | 860.70 | 481.38 | 0.76 |
| LightGBM | 859.98 | 528.52 | 0.71 |

Validation MAE refers to the selected candidate fitted on 2021–2023 and validated on 2024. Final training MAE is an in-sample score after refitting on 2021–2024, not an independent test score. The reported times refer only to the final refits, excluding hyperparameter search.

### 4.2. Zero-shot Chronos models

The Chronos models are loaded from pretrained checkpoints with no task-specific optimization, hyperparameter search or fine-tuning. Each variant receives the most recent 8,192 observed hourly consumption values immediately preceding the daily forecast origin. The window moves forward by 24 hours each day, while the pretrained model weights remain unchanged.

| Setting | Chronos-2 Univariate | Chronos-2 Covariates | Chronos-3 Covariates |
|---|---|---|---|
| Checkpoint | `amazon/chronos-2` | `amazon/chronos-2` | `amazon/chronos-3-small` |
| Pipeline | `Chronos2Pipeline` | `Chronos2Pipeline` | `Chronos3Pipeline` |
| Context length | 8,192 h | 8,192 h | 8,192 h |
| Prediction length | 24 h | 24 h | 24 h |
| Past target observations | Yes | Yes | Yes |
| Past calendar features | No | Yes | Yes |
| Known future calendar features | No | Yes | Yes |
| Fine-tuning | No | No | No |
| Point estimate | Median | Median | Median |

**Chronos-2 (Univariate)** receives only timestamps and historical electricity consumption. It has no explicit holiday labels and must infer recurring patterns from the target time series.

**Chronos-2 (Covariates)** uses the same pretrained model as the univariate variant but also receives the six calendar features for the historical context and the 24 future hours. Only features known in advance are included in the future covariate dataframe; actual future demand is never supplied.

**Chronos-3 (Covariates)** uses the Small checkpoint and the same context length, forecast horizon, calendar covariates, forecast origins and median prediction rule as Chronos-2 (Covariates).

#### Context length is not training length

XGBoost and LightGBM learn from four complete years of supervised training data, including past occurrences of Eid. Their inference inputs contain selected recent lag values spanning up to 14 days. In contrast, Chronos receives a dense rolling sequence of 8,192 hours (approximately 341 days), without updating its weights on the EPİAŞ dataset.

The interval between consecutive occurrences of the same Eid is around 354 days, exceeding the selected 341-day Chronos context. Consequently, the previous year's occurrence of that same Eid is generally outside the explicit context window. The supervised models can nevertheless learn historical holiday responses through their training data. This is a possible explanation for their performance on certain holiday groups, not a demonstrated causal mechanism.

### 4.3. Baselines

**Naive-24.** Predicts each hour's consumption using the actual consumption at the same hour one day earlier: `forecast(t) = actual(t - 24h)`. It is a simple, training-free baseline that can adapt to the recent consumption level but may react late to abrupt holiday transitions.

**4-Year Historical Average.** Computes the mean consumption over 2021–2024 for each matching calendar month, day and hour. The resulting fixed profile is reused in both test years. It requires no learned model or iterative optimization. It intentionally does not adapt to recent demand growth, changing weekdays or moving religious holidays.

## 5. Evaluation

All error metrics are computed from **hourly** predictions on the same test observations, before any visual aggregation or interpolation.

- **MAE (MWh):** Mean absolute prediction error.
- **RMSE (MWh):** Root mean squared error; penalizes larger errors more heavily.
- **MAPE (%):** Mean absolute percentage error relative to actual consumption.
- **WAPE (%):** Sum of absolute errors divided by the sum of absolute actual consumption, multiplied by 100.

Lower values indicate better forecasting accuracy. MAPE excludes zero-valued actual observations; WAPE is undefined if its denominator is zero.

### Evaluation groups

| Group | Hours | Definition |
|---|---:|---|
| Overall | 16,968 | All evaluated hours, including holidays |
| Normal hours | 16,178 | Excludes public holidays and religious holiday eves |
| Fixed-date public holidays | 358 | Public-holiday hours not belonging to Eid or its eves |
| Moving religious holidays | 336 | Eid al-Fitr and Eid al-Adha, excluding their eves |
| Eid al-Fitr | 144 | Two three-day holidays |
| Eid al-Adha | 192 | Two four-day holidays |
| Holiday eves | 96 | Four complete religious holiday eves |

The normal-hours group includes ordinary weekends. The overall MAPE is not a normal-week-only MAPE. Eid-specific MAPEs exclude eve observations, which are reported separately.

### Test-period religious holidays

| Holiday | 2025 | 2026 |
|---|---|---|
| Eid al-Fitr | 30 March – 1 April | 20–22 March |
| Eid al-Adha | 6–9 June | 27–30 May |

## 6. Results

### Hourly error comparison — 2025–2026

Bold values indicate the best result in each column.

| Model | MAE (MWh) | RMSE (MWh) | MAPE (%) | WAPE (%) | Eid al-Fitr MAPE (%) | Eid al-Adha MAPE (%) | Holiday Eves MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chronos-3 (Covariates) | **562.87** | **869.78** | **1.41** | **1.39** | **7.53** | 7.22 | 5.83 |
| Chronos-2 (Covariates) | 664.90 | 1,065.89 | 1.68 | 1.64 | 11.79 | 8.24 | 8.80 |
| Chronos-2 (Univariate) | 727.42 | 1,223.30 | 1.84 | 1.79 | 13.01 | 7.21 | 14.20 |
| XGBoost | 926.45 | 1,326.25 | 2.29 | 2.28 | 8.35 | **5.02** | **3.07** |
| LightGBM | 934.09 | 1,338.01 | 2.32 | 2.30 | 9.46 | 5.23 | 3.09 |
| Naive-24 | 2,257.76 | 3,466.79 | 5.66 | 5.56 | 9.57 | 7.04 | 16.41 |
| 4-Year Historical Average | 4,349.91 | 5,058.20 | 10.61 | 10.71 | 29.48 | 31.94 | 15.76 |

Source: the final hourly forecast error table in `results/final/quarterly_forecasts_daily.pdf`.

### Discussion

- **Overall forecasting:** Chronos-3 achieves the lowest error across all four aggregate metrics, with 1.41% MAPE and 562.87 MWh MAE. Both Chronos-2 variants also outperform the supervised tree models on the combined test set.
- **Effect of covariates:** Calendar information improves Chronos-2 overall MAPE from 1.84% to 1.68%, Eid al-Fitr MAPE from 13.01% to 11.79%, and eve MAPE from 14.20% to 8.80%. However, Eid al-Adha MAPE increases from 7.21% to 8.24%; the benefit is not uniform across holiday types.
- **Moving religious holidays:** Both supervised models outperform both Chronos-2 variants on Eid al-Fitr, Eid al-Adha and holiday eves. Chronos-3 is best on Eid al-Fitr, whereas XGBoost achieves the best Eid al-Adha and eve scores (5.02% and 3.07%).
- **Supervised model comparison:** XGBoost and LightGBM have very similar overall performance. LightGBM has the slightly lower validation MAE, while XGBoost has the slightly lower test MAE and MAPE.
- **Baseline comparison:** All five learned/pretrained forecasting variants outperform both baselines on the overall metrics. Naive-24 substantially outperforms the fixed historical average, showing the value of recent consumption information. The fixed historical average struggles to capture rising demand and religious holidays that shift across calendar dates.

The overall ranking does not establish the ranking for normal weeks alone. The detailed group-level results should be used for any claim restricted to non-holiday hours.

### Figures

The final report produces eight quarterly plots for 2025 Q1–Q4 and 2026 Q1–Q4, with actual consumption and all seven predictions. Eid al-Fitr and Eid al-Adha are highlighted using colored regions.

The daily plots show the mean of the 24 hourly consumption values, expressed in GWh, with shape-preserving interpolation used only for visual readability. The separate Eid-window figure preserves hourly observations and marks the religious holidays and their eves. Neither daily aggregation nor interpolation affects the numerical error metrics.

Generated outputs (available after running the reporting script):

- [Full forecast report (PDF)](results/final/quarterly_forecasts_daily.pdf)
- [Religious holiday windows](results/final/eid_windows.png)
- [Error comparison table](results/final/error_comparison.png)
- [Error comparison CSV](results/final/error_comparison.csv)
- [Detailed group and year metrics](results/final/error_comparison_all_groups.csv)
- [All hourly forecasts](results/final/all_hourly_predictions.csv)

## 7. Reproducibility

### Environment

The boosting models are lightweight enough for local CPU training. Chronos inference uses CUDA in the main configuration and can be run on CPU or an alternative GPU environment if needed.

Run the following commands from the repository root. Place the original yearly EPİAŞ exports in `unprocessed_data/` with filenames `2021.csv` through `2026.csv`.

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

The Chronos dependency is pinned to `chronos-forecasting==3.0.0` in the unified requirements file. A CUDA-compatible PyTorch installation is required for GPU inference. The pretrained checkpoints are downloaded automatically on first use.

### One-command reproduction

From the repository root, run:

```bash
bash run.sh
```

This command installs the dependencies from the single requirements file, preprocesses the raw data, tunes and refits the boosting models, evaluates them and the baselines, generates all three Chronos forecasts and creates the final report. Existing matching Chronos checkpoints are resumed. Boosting models and final reports are regenerated.

Use `DEVICE=cpu bash run.sh` for CPU-only inference, or set `CHRONOS_DIR` to an unused directory to generate new Chronos forecasts instead of resuming. The individual commands below can also be used to run each stage separately.

For exact environment provenance, record the installed package versions after a successful run using `python -m pip freeze > requirements-lock.txt` from the active virtual environment. The main requirements file pins Chronos and specifies compatible version ranges for the other direct dependencies; it is not an exact lockfile.

### Prepare the dataset and train the supervised models

```bash
python unprocessed_data/preprocess.py --input unprocessed_data --output src
python -m src.train
python -m src.evaluate
```

The training script performs validation-based hyperparameter selection followed by final refitting. The evaluation script loads the saved models and generates supervised forecasts and baselines.

### Generate zero-shot forecasts

```bash
python -m src.chronos_predict --variant chronos2_covariates --device cuda --context-length 8192
python -m src.chronos_predict --variant chronos2_univariate --device cuda --context-length 8192
python -m src.chronos_predict --variant chronos3 --device cuda --context-length 8192 --chronos3-size small
```

The Chronos runner saves forecasts after each complete day. Repeating a command with the same settings resumes from the last completed day. Its JSON metadata records the model ID, context length, dependency version, covariates, device and dataset hash. If these settings or dataset contents change, use a new output directory. CPU runs may use `--device cpu` with a compatible output directory.

### Generate the final report

```bash
python -m src.final_report
```

Optional quarterly plots at the original hourly resolution:

```bash
python -m src.final_report --resolution hourly
```

Use `--no-smooth` for daily plots with straight line segments. The reporting script checks timestamp alignment and forecast completeness before combining the results.

### Repository layout

```text
.
├── README.md
├── requirements.txt
├── run.sh
├── unprocessed_data/
│   ├── preprocess.py
│   └── 2021.csv ... 2026.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── baseline.py
│   ├── metrics.py
│   ├── chronos_predict.py
│   ├── final_report.py
│   ├── train.csv
│   └── test.csv
└── results/
    ├── calendar/       # Fitted models, validation logs and boosting forecasts
    ├── chronos/        # Chronos predictions and run metadata
    └── final/          # Combined hourly predictions, figures and metrics
```

## 8. Limitations

- The study evaluates a 24-hour horizon with daily updates of observed history. Its results do not establish performance for a fixed-origin seven-day forecast or for forecasting an entire Eid without intermediate observations.
- The supervised models and foundation models differ in their pretraining, task-specific fitting and historical input representations. This is a comparison of forecasting systems under a common operational horizon, not an architecture-only comparison.
- The training split and daily forecast information boundaries prevent direct use of unavailable future EPİAŞ targets in this implementation. However, possible overlap between the historical test period and the pretrained Chronos checkpoints' training data is unknown.
- COVID-19-related effects and the February 2023 earthquakes are not explicitly modeled or excluded. No causal claims about their effects are made.
- Weather, administrative leave and long-term demand trend variables are not provided. Some exceptional consumption changes may consequently remain difficult to predict.
- The religious holiday results cover only two occurrences of each holiday. A strong result for one group is not evidence of universal superiority across future holidays.
- Results are retrospective point-forecast metrics; no statistical significance tests or predictive uncertainty intervals are reported.

## 9. Conclusion

Under the daily rolling-origin evaluation protocol, Chronos-3 offers the strongest overall forecasting accuracy. Chronos-2 also performs well without task-specific training, and adding calendar covariates improves its overall accuracy. Nevertheless, XGBoost and LightGBM remain highly competitive during moving religious holidays, with XGBoost yielding the lowest observed error during Eid al-Adha and religious holiday eves.

The results show why electricity forecasting systems should be assessed both across the full test period and on specific calendar events. A model that minimizes aggregate error is not necessarily the best model for every operationally important holiday.

## References

- [EPİAŞ Transparency Platform](https://seffaflik.epias.com.tr)
- [Chronos-2 research paper](https://arxiv.org/abs/2510.15821)
- [Chronos forecasting repository](https://github.com/amazon-science/chronos-forecasting)
- [Chronos-2 checkpoint](https://huggingface.co/amazon/chronos-2)
- [Chronos-3 Small checkpoint](https://huggingface.co/amazon/chronos-3-small)

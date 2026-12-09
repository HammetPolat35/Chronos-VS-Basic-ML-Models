# 2021–2024 training / 2025–2026 test

Copy preprocess.py and src/{data.py,train.py,evaluate.py,train.csv,test.csv} into the existing project root and src folder respectively. Back up previously modified files first. Keep your own models.py, config.py, metrics.py and requirements.txt.

Processed CSVs were generated from the six supplied EPİAŞ files. To reproduce, from the repo root:

    python preprocess.py --input /path/to/raw/csvs --output src

The raw directory must contain 2021.csv through 2026.csv, with semicolon delimiters and Turkish decimal formatting.

From the repository root, with the existing environment activated:

    python -m src.train --results-dir results/2021_2024
    python -m src.evaluate --results-dir results/2021_2024

Do not use old validation results or --refit-only for the first training run.
Each candidate is trained on 2021–2023, selected by 2024 MAE, and the winning parameters are used to fit a fresh model on 2021–2024. Both final models stay fixed during 2025–2026 testing. Previous actual observations are available for daily lag features. Test metrics are saved both overall and by year.

Counts: train.csv 35,064 rows; test.csv 16,989 rows. After lag warm-up: 25,944 fit / 8,784 validation / 34,728 final fit rows. After dropping the partial last test day: 8,760 test rows in 2025 and 8,208 in 2026 through December 8.

The 2021 Ramadan and Kurban feast start dates are May 13 and July 20 (Diyanet 2021 calendar). Existing holiday and lag definitions have not been changed.

The preprocessing and workflow were smoke-tested using a substitute tree estimator; actual XGBoost/LightGBM training needs your local installed dependencies.

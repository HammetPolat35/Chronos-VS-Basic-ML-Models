from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "src"
RESULTS_DIR = ROOT / "results"
SEED = 51
N_JOBS = 4
LAGS = (24, 48, 168, 336)
HOLIDAY_FEATURES = ("is_public_holiday", "is_ramadan", "is_kurban", "is_arife")
CALENDAR_FEATURES = ("hour", "is_weekend", *HOLIDAY_FEATURES)
TARGET = "consumption_mwh"
MODEL_NAMES = ("xgboost", "lightgbm")

def feature_names(calendar=True):
    base = CALENDAR_FEATURES if calendar else ("hour", "is_weekend")
    return list(base) + [f"lag_{lag}" for lag in LAGS]

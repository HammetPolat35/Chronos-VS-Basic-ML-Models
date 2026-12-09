import pandas as pd
from .config import CALENDAR_FEATURES, LAGS, TARGET

def load_csv(path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    required = ["timestamp", TARGET, *CALENDAR_FEATURES]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df[required].sort_values("timestamp").reset_index(drop=True)
    if df.isna().any().any() or df.timestamp.duplicated().any():
        raise ValueError(f"{path}: missing values or duplicate timestamps")
    if not df.timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError(f"{path}: hourly timestamps are not continuous")
    if not df.hour.eq(df.timestamp.dt.hour).all():
        raise ValueError(f"{path}: hour does not match timestamp")
    return df

def complete_days(df):
    # Drop incomplete days (including the partially recorded final test day).
    count = df.groupby(df.timestamp.dt.normalize()).timestamp.transform("size")
    return df.loc[count.eq(24)].reset_index(drop=True)

def add_lags(df):
    df = df.copy()
    if not df.timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Cannot create row-based lags across timestamp gaps")
    for lag in LAGS:
        df[f"lag_{lag}"] = df[TARGET].shift(lag)
    return df.dropna(subset=[f"lag_{lag}" for lag in LAGS]).reset_index(drop=True)

def training_data(data_dir):
    raw = load_csv(data_dir / "train.csv")
    if set(raw.timestamp.dt.year.unique()) != {2021, 2022, 2023, 2024}:
        raise ValueError("train.csv must contain 2021–2024")
    if raw.timestamp.iloc[0] != pd.Timestamp("2021-01-01") or raw.timestamp.iloc[-1] != pd.Timestamp("2024-12-31 23:00"):
        raise ValueError("train.csv must span all four complete years")
    df = complete_days(add_lags(raw))
    return df

def testing_data(data_dir):
    train = load_csv(data_dir / "train.csv")
    test = load_csv(data_dir / "test.csv")
    if set(train.timestamp.dt.year.unique()) != {2021, 2022, 2023, 2024}:
        raise ValueError("Invalid training years")
    if set(test.timestamp.dt.year.unique()) != {2025, 2026}:
        raise ValueError("test.csv must contain 2025–2026")
    if train.timestamp.iloc[0] != pd.Timestamp("2021-01-01") or test.timestamp.iloc[0] != pd.Timestamp("2025-01-01"):
        raise ValueError("Expected complete training years and test starting 2025-01-01")
    if test.timestamp.iloc[0] - train.timestamp.iloc[-1] != pd.Timedelta(hours=1):
        raise ValueError("Train and test boundary is not continuous")
    context = pd.concat([train.tail(max(LAGS)), test], ignore_index=True)
    # Every lag >=24, so even for 23:00 the value is available
    # at midnight of the forecast day. Later days use newly observed history.
    return complete_days(add_lags(context).loc[lambda x: x.timestamp.dt.year.between(2025, 2026)])

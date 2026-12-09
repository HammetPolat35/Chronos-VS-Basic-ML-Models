import pandas as pd


def historical_average(train, test):
    """Fixed mean consumption for each calendar month, day and hour."""
    keys = ["month", "day", "hour"]
    history = train[["timestamp", "consumption_mwh"]].copy()
    future = test[["timestamp"]].copy()

    if set(history.timestamp.dt.year.unique()) != {2021, 2022, 2023, 2024}:
        raise ValueError("Historical average requires 2021–2024 only")

    for df in (history, future):
        df["month"] = df.timestamp.dt.month
        df["day"] = df.timestamp.dt.day
        df["hour"] = df.timestamp.dt.hour

    averages = (
        history.groupby(keys)["consumption_mwh"]
        .mean()
        .rename("historical_average")
        .reset_index()
    )

    predictions = future.merge(
        averages, on=keys, how="left", sort=False, validate="many_to_one"
    )
    if len(predictions) != len(test) or predictions.historical_average.isna().any():
        raise ValueError("Missing historical average for a test timestamp")

    return predictions.historical_average.to_numpy()

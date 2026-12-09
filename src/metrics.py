import numpy as np
import pandas as pd

def scores(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    err = pred - y
    mask = y != 0
    return {
        "n": len(y),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape_percent": float(100 * np.mean(np.abs(err[mask] / y[mask]))) if mask.any() else np.nan,
        "wape_percent": float(100 * np.abs(err).sum() / np.abs(y).sum()) if np.abs(y).sum() else np.nan,
        "bias_mwh": float(err.mean()),
    }

def evaluate_groups(df, prediction_columns):
    moving = df.is_ramadan.eq(1) | df.is_kurban.eq(1)
    holiday = df.is_public_holiday.eq(1)
    arife = df.is_arife.eq(1)
    groups = {
        "overall": pd.Series(True, index=df.index),
        "normal_hours": ~(holiday | arife | moving),
        "fixed_only_holidays": holiday & ~moving & ~arife,
        "moving_holidays": moving,
        "ramazan": df.is_ramadan.eq(1),
        "kurban": df.is_kurban.eq(1),
        "arife": arife,
    }
    rows = []
    for name in prediction_columns:
        for group, mask in groups.items():
            if mask.any():
                rows.append({"model": name, "group": group,
                             **scores(df.loc[mask, "consumption_mwh"], df.loc[mask, name])})
    return pd.DataFrame(rows)

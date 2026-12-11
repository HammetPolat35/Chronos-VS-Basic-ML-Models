"""Generate fixed-model, day-ahead Chronos predictions without look-ahead."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CALENDAR_FEATURES, DATA_DIR, RESULTS_DIR, TARGET
from .data import load_csv, testing_data

VARIANTS = ("chronos2_covariates", "chronos2_univariate", "chronos3")


def median_column(frame):
    for col in frame.columns:
        if str(col) in ("0.5", "0.50"):
            return col
    raise ValueError(f"No median quantile in forecast columns: {list(frame.columns)}")


def forecast_day(pipeline, past, day, use_covariates):
    covariates = list(CALENDAR_FEATURES) if use_covariates else []
    context = past[["timestamp", TARGET, *covariates]].copy()
    context["item_id"] = "turkiye"
    kwargs = dict(
        prediction_length=24, quantile_levels=[0.5],
        id_column="item_id", timestamp_column="timestamp", target=TARGET,
    )
    if use_covariates:
        future = day[["timestamp", *covariates]].copy()
        future["item_id"] = "turkiye"
        kwargs["future_df"] = future
    # Pass the extended context explicitly, rather than relying on defaults.
    if len(past) > 8192:
        kwargs["context_length"] = len(past)
    # Never supply the actual target for the forecast day.
    prediction = pipeline.predict_df(context, **kwargs)
    prediction["timestamp"] = pd.to_datetime(prediction["timestamp"])
    prediction = prediction.sort_values("timestamp").reset_index(drop=True)
    expected = day.timestamp.reset_index(drop=True)
    if len(prediction) != 24 or not prediction.timestamp.equals(expected):
        raise ValueError("Chronos returned unexpected forecast timestamps")
    median = prediction[median_column(prediction)].astype(float).to_numpy()
    if not np.isfinite(median).all():
        raise ValueError("Chronos returned non-finite forecasts")
    return median


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Defaults to results/chronos for 8192 hours, otherwise results/chronos_<context>.")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--context-length", type=int, default=8192)
    p.add_argument("--chronos3-size", choices=["tiny", "mini", "small", "base", "large"], default="small")
    p.add_argument("--max-days", type=int, default=None,
                   help="Optional incremental run limit; rerun to continue.")
    args = p.parse_args()
    max_context = 32768 if args.variant == "chronos3" else 8192
    if not 24 <= args.context_length <= max_context:
        p.error(f"{args.variant}: context length must be in [24, {max_context}]")
    if args.output_dir is None:
        args.output_dir = RESULTS_DIR / ("chronos" if args.context_length == 8192
                                         else f"chronos_{args.context_length}")
    if args.max_days is not None and args.max_days < 1:
        p.error("--max-days must be positive")

    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline
    from importlib.metadata import version

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu or a GPU runtime.")
    use_covariates = args.variant != "chronos2_univariate"
    model_id = ("amazon/chronos-3-" + args.chronos3_size
                if args.variant == "chronos3" else "amazon/chronos-2")
    train = load_csv(args.data_dir / "train.csv")
    raw_test = load_csv(args.data_dir / "test.csv")
    test = testing_data(args.data_dir)
    history = pd.concat([train, raw_test], ignore_index=True)
    days = list(test.groupby(test.timestamp.dt.normalize(), sort=True))
    if not days or any(len(day) != 24 for _, day in days):
        raise ValueError("Expected complete daily test periods")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{args.variant}.csv"
    meta = path.with_suffix(".json")
    hash_data = hashlib.sha256()
    for name in ("train.csv", "test.csv"):
        hash_data.update((args.data_dir / name).read_bytes())
    settings = dict(
        model=model_id, variant=args.variant, context_length=args.context_length,
        quantile=0.5, covariates=list(CALENDAR_FEATURES) if use_covariates else [],
        dataset_sha256=hash_data.hexdigest(), chronos_version=version("chronos-forecasting"),
        device=args.device,
    )
    if path.exists():
        if not meta.exists() or json.loads(meta.read_text()) != settings:
            raise ValueError(f"{path}: settings changed; use a new output directory")
        completed = pd.read_csv(path, parse_dates=["timestamp"])
        if list(completed.columns) != ["timestamp", args.variant]:
            raise ValueError("Invalid checkpoint columns")
        if (len(completed) % 24 or len(completed) > len(test)
                or not completed.timestamp.equals(test.timestamp.iloc[:len(completed)].reset_index(drop=True))
                or not np.isfinite(completed[args.variant]).all()):
            raise ValueError("Invalid forecast checkpoint")
    else:
        completed = pd.DataFrame(columns=["timestamp", args.variant])
        meta.write_text(json.dumps(settings, indent=2))
    already = len(completed) // 24
    if already == len(days):
        print(f"Already complete: {path}")
        return
    cls = Chronos3Pipeline if args.variant == "chronos3" else Chronos2Pipeline
    pipeline = cls.from_pretrained(model_id, device_map=args.device)
    if args.context_length > 8192:
        capacity = getattr(pipeline, "model_context_length", None)
        if capacity is None or capacity < args.context_length:
            raise RuntimeError(
                f"Loaded pipeline reports context capacity {capacity}; "
                f"requested {args.context_length}. Check model and chronos-forecasting version."
            )
        print(f"Chronos-3 context: {args.context_length:,} hourly observations; "
              f"loaded model capacity: {capacity:,}", flush=True)
    remaining = days[already:]
    if args.max_days is not None:
        remaining = remaining[:args.max_days]
    for step, (origin, day) in enumerate(remaining, start=already + 1):
        position = history.timestamp.searchsorted(origin)
        past = history.iloc[max(0, position - args.context_length):position]
        if len(past) < args.context_length or past.timestamp.iloc[-1] >= origin:
            raise ValueError("Insufficient history or future leakage")
        if step == already + 1:
            print(f"Forecast origin {origin} | context {len(past):,} hours: "
                  f"{past.timestamp.iloc[0]} to {past.timestamp.iloc[-1]}", flush=True)
        with torch.inference_mode():
            values = forecast_day(pipeline, past, day, use_covariates)
        block = pd.DataFrame({"timestamp": day.timestamp.to_numpy(), args.variant: values})
        completed = pd.concat([completed, block], ignore_index=True) if len(completed) else block
        temp = path.with_suffix(".tmp")
        completed.to_csv(temp, index=False)
        temp.replace(path)
        if step == 1 or step % 10 == 0 or step == len(days):
            print(f"{args.variant}: {step}/{len(days)} days; {origin:%Y-%m-%d}", flush=True)
    print(f"Saved {len(completed)} hourly forecasts to {path}")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path
import time
import joblib
import pandas as pd
from .config import DATA_DIR, RESULTS_DIR, MODEL_NAMES, feature_names
from .data import testing_data, load_csv
from .baseline import historical_average
from .metrics import evaluate_groups

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--model", choices=["all", *MODEL_NAMES], default="all")
    p.add_argument("--calendar", choices=["yes", "no"], default="yes")
    args = p.parse_args()
    out = args.results_dir / ("calendar" if args.calendar == "yes" else "no_holiday")
    data = testing_data(args.data_dir)
    if data.empty:
        raise ValueError("No complete test days")
    columns = list(MODEL_NAMES if args.model == "all" else [args.model])
    for name in columns:
        artifact = joblib.load(out / f"{name}.joblib")
        if (not artifact.get("final_refit")
                or pd.Timestamp(artifact.get("train_start", "NaT")).year != 2021
                or pd.Timestamp(artifact.get("train_end", "NaT")) != pd.Timestamp("2024-12-31 23:00")):
            raise ValueError(f"{name}: train a final model on 2021–2024 before evaluating.")
        if artifact["features"] != feature_names(args.calendar == "yes"):
            raise ValueError("Saved model features do not match experiment")
        start = time.perf_counter()
        data[name] = artifact["model"].predict(data[artifact["features"]])
        print(name, "batch inference seconds:", round(time.perf_counter() - start, 4))
    data["naive_24"] = data.lag_24
    data["naive_168"] = data.lag_168
    history = load_csv(args.data_dir / "train.csv")
    data["historical_average"] = historical_average(history, data)
    columns += ["naive_24", "naive_168", "historical_average"]
    report = evaluate_groups(data, columns)
    yearly_reports = []
    for year, subset in data.groupby(data.timestamp.dt.year):
        yearly_reports.append(evaluate_groups(subset, columns).assign(year=year))
    yearly_report = pd.concat(yearly_reports, ignore_index=True)
    suffix = "" if args.model == "all" else "_" + args.model
    data.to_csv(out / f"predictions{suffix}.csv", index=False)
    report.to_csv(out / f"test_metrics{suffix}.csv", index=False)
    yearly_report.to_csv(out / f"test_metrics_by_year{suffix}.csv", index=False)
    print(report.to_string(index=False))
    print("\nPer-year results:")
    print(yearly_report.to_string(index=False))
    print("Test period:", data.timestamp.min(), "to", data.timestamp.max())

if __name__ == "__main__":
    main()

import argparse
import json
import hashlib
import time
import joblib
import pandas as pd

from pathlib import Path

from .config import (
    DATA_DIR,
    RESULTS_DIR,
    MODEL_NAMES,
    TARGET,
    feature_names,
)
from .data import training_data
from .metrics import scores
from .models import build_model, candidates


def save_model(path, artifact):
    # Do not overwrite a working checkpoint until the new file is saved.
    tmp = path.with_suffix(".tmp")
    joblib.dump(artifact, tmp)
    tmp.replace(path)


def final_refit(name, best_params, best_mae, data, features, out):
    print(f"\nFinal training: {name} on 2021–2024 ({len(data)} samples)")
    final_model = build_model(name, best_params)
    start = time.perf_counter()
    final_model.fit(data[features], data[TARGET])
    final_seconds = time.perf_counter() - start
    final_metrics = scores(data[TARGET], final_model.predict(data[features]))

    save_model(out / f"{name}.joblib", {
        "model": final_model,
        "features": features,
        "params": best_params,
        "train_start": str(data.timestamp.min()),
        "train_end": str(data.timestamp.max()),
        # Score of the candidate fitted on 2021–2023, not the refitted model.
        "validation_mae": best_mae,
        "final_refit": True,
        "final_training_samples": len(data),
        "final_training_seconds": final_seconds,
        "final_train_mae": final_metrics["mae"],
        "final_train_rmse": final_metrics["rmse"],
    })

    print(f"Final training MAE: {final_metrics['mae']:.2f}")
    print(f"Final training time: {final_seconds:.2f}s")
    print(f"Final model saved: {out / f'{name}.joblib'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--model", choices=["all", *MODEL_NAMES], default="all")
    parser.add_argument("--calendar", choices=["yes", "no"], default="yes")
    parser.add_argument(
        "--refit-only", action="store_true",
        help="Reuse a completed validation search and fit once on 2021–2024."
    )
    args = parser.parse_args()

    features = feature_names(args.calendar == "yes")
    experiment = "calendar" if args.calendar == "yes" else "no_holiday"
    out = args.results_dir / experiment
    out.mkdir(parents=True, exist_ok=True)

    data = training_data(args.data_dir)
    train = data[data.timestamp.dt.year < 2024]
    val = data[data.timestamp.dt.year == 2024]
    if train.empty or val.empty:
        raise ValueError("Both training (2021–2023) and validation (2024) are required.")

    # Bind refit-only to this specific data, period and feature set.
    signature = hashlib.sha256(
        pd.util.hash_pandas_object(data[["timestamp", TARGET, *features]], index=False).values.tobytes()
        + json.dumps(features).encode()
    ).hexdigest()

    X_train, y_train = train[features], train[TARGET]
    X_val, y_val = val[features], val[TARGET]
    print(f"Training samples:   {len(train)}")
    print(f"Validation samples: {len(val)}")
    print(f"Final training:    {len(data)}")
    print(f"Features:          {len(features)}")

    selected_models = MODEL_NAMES if args.model == "all" else [args.model]

    for name in selected_models:
        model_candidates = candidates(name)
        if not model_candidates:
            raise ValueError(f"No candidates for {name}")

        if args.refit_only:
            history = pd.read_csv(out / f"{name}_validation.csv")
            if "data_signature" not in history or not history["data_signature"].eq(signature).all():
                raise ValueError("Stored search belongs to a different dataset or feature set. Run a fresh search.")
            if len(history) != len(model_candidates):
                raise ValueError(f"{name}: validation search is incomplete or candidate count changed.")
            # Ensure logged candidates match the current search space and order.
            for logged, expected in zip(history["params"], model_candidates):
                if json.loads(logged) != expected:
                    raise ValueError(f"{name}: validation candidates do not match current models.py.")
            best = history.loc[history["val_mae"].idxmin()]
            final_refit(name, json.loads(best["params"]), float(best["val_mae"]),
                        data, features, out)
            continue

        best_mae = float("inf")
        best_params = None
        rows = []
        print(f"\nTraining {name}")
        print(f"Total trials: {len(model_candidates)}")

        for i, params in enumerate(model_candidates, start=1):
            model = build_model(name, params)
            start = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - start

            train_pred = model.predict(X_train)
            start = time.perf_counter()
            val_pred = model.predict(X_val)
            inference_time = time.perf_counter() - start

            train_metrics = scores(y_train, train_pred)
            val_metrics = scores(y_val, val_pred)
            gap = val_metrics["mae"] - train_metrics["mae"]

            rows.append({
                "trial": i,
                "data_signature": signature,
                "params": json.dumps(params),
                "train_mae": train_metrics["mae"],
                "val_mae": val_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "val_rmse": val_metrics["rmse"],
                "train_val_gap": gap,
                "val_mape": val_metrics["mape_percent"],
                "val_wape": val_metrics["wape_percent"],
                "training_seconds": train_time,
                "inference_seconds": inference_time,
            })

            print(
                f"[{i:02d}/{len(model_candidates)}] "
                f"Train MAE: {train_metrics['mae']:.2f} | "
                f"Val MAE: {val_metrics['mae']:.2f} | "
                f"Gap: {gap:.2f} | "
                f"Time: {train_time:.2f}s"
            )

            if val_metrics["mae"] < best_mae:
                best_mae = val_metrics["mae"]
                best_params = params
                save_model(out / f"{name}.joblib", {
                    "model": model,
                    "features": features,
                    "params": best_params,
                    "train_start": str(train.timestamp.min()),
                    "train_end": str(train.timestamp.max()),
                    "validation_mae": best_mae,
                    "final_refit": False,
                })
                print("  --> New best model saved!")

            pd.DataFrame(rows).to_csv(out / f"{name}_validation.csv", index=False)
            del model

        if best_params is None:
            raise RuntimeError(f"No valid candidate for {name}")

        print("\n" + "=" * 60)
        print(f"MODEL: {name}")
        print(f"BEST VALIDATION MAE: {best_mae:.2f}")
        print(f"BEST PARAMETERS: {best_params}")
        print("=" * 60)

        final_refit(name, best_params, best_mae, data, features, out)


if __name__ == "__main__":
    main()

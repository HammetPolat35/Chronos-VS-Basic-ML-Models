from sklearn.model_selection import ParameterSampler
from .config import N_JOBS, SEED

N_TRIALS = 50

XGBOOST_PARAMS = {
    "n_estimators": [200, 500, 1000],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "min_child_weight": [1, 5, 10],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "reg_alpha": [0, 0.1, 1],
    "reg_lambda": [1, 5, 10],
}

LIGHTGBM_PARAMS = {
    "n_estimators": [200, 500, 1000],
    "max_depth": [3, 5, 7],
    "num_leaves": [7, 15, 31, 63],
    "learning_rate": [0.01, 0.05, 0.1],
    "min_child_samples": [10, 20, 50],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "reg_alpha": [0, 0.1, 1],
    "reg_lambda": [1, 5, 10],
}


def candidates(name):

    if name == "xgboost":
        return list(
            ParameterSampler(
                XGBOOST_PARAMS,
                n_iter=N_TRIALS,
                random_state=SEED
            )
        )

    if name == "lightgbm":
        samples = ParameterSampler(
            LIGHTGBM_PARAMS,
            n_iter=N_TRIALS * 5,
            random_state=SEED
        )

        valid_samples = [
            p for p in samples
            if p["num_leaves"] <= 2 ** p["max_depth"]
        ]

        return valid_samples[:N_TRIALS]

    raise ValueError(f"Unknown model: {name}")


def build_model(name, params):

    common = {
        "random_state": SEED,
        "n_jobs": N_JOBS,
    }

    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            device="cpu",
            booster="gbtree",
            **common,
            **params
        )

    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="regression",
            boosting_type="gbdt",
            device_type="cpu",
            subsample_freq=1,
            verbosity=-1,
            **common,
            **params
        )

    raise ValueError(f"Unknown model: {name}")
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


STATION_FEATURES = [
    "visibility_m",
    "isd_wind_speed_mps",
    "isd_temperature_c",
    "isd_dew_point_c",
    "isd_pressure_hpa",
    "isd_dew_point_depression_c",
]
ERA5_FEATURES = [
    "temperature_c",
    "dew_point_c",
    "pressure_hpa",
    "cloud_fraction",
    "era5_wind_speed_mps",
    "era5_wind_direction_deg",
]


def regression_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def run_horizon(frame, horizon):
    target = f"visibility_{horizon}h_m"
    low_visibility_target = f"low_visibility_{horizon}h"
    frame = frame.dropna(subset=[target])

    train = frame[frame["split"] == "train"]
    validation = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]
    test = test.dropna(subset=[target, "visibility_m"])
    if train.empty or validation.empty or test.empty:
        raise ValueError(f"Missing chronological split data for horizon {horizon}")

    y_train = train[target]
    valid_train = y_train.notna()
    y_train = y_train.loc[valid_train]

    persistence_test = test["visibility_m"]

    persistence_fog = (persistence_test < 1000).astype(int)
    test_fog = test[low_visibility_target].astype(int)

    results = {
        "horizon_hours": horizon,
        "rows": {
            "train": int(len(y_train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
            "test_low_visibility_events": int(test_fog.sum()),
        },
        "visibility": {
            "persistence": regression_metrics(test[target], persistence_test),
        },
        "low_visibility": {
            "persistence": {
                "F1": float(f1_score(test_fog, persistence_fog, zero_division=0)),
                "precision": float(
                    precision_score(test_fog, persistence_fog, zero_division=0)
                ),
                "recall": float(
                    recall_score(test_fog, persistence_fog, zero_division=0)
                ),
            },
        },
    }
    y_low_visibility_train = (y_train < 1000).astype(int)

    for model_name, feature_names in (
        ("station_only", STATION_FEATURES),
        ("station_plus_era5", STATION_FEATURES + ERA5_FEATURES),
    ):
        available_features = [
            feature for feature in feature_names if feature in frame.columns
        ]
        x_train = train.loc[valid_train, available_features]
        x_test = test[available_features]

        ridge = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=1.0),
        )
        ridge.fit(x_train, y_train)
        ridge_test = ridge.predict(x_test)
        results["visibility"][model_name] = regression_metrics(
            test[target], ridge_test
        )

        low_visibility_model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        )
        low_visibility_model.fit(x_train, y_low_visibility_train)
        probability = low_visibility_model.predict_proba(x_test)[:, 1]
        prediction = (probability >= 0.5).astype(int)
        results["low_visibility"][model_name] = {
            "F1": float(f1_score(test_fog, prediction, zero_division=0)),
            "precision": float(
                precision_score(test_fog, prediction, zero_division=0)
            ),
            "recall": float(
                recall_score(test_fog, prediction, zero_division=0)
            ),
            "Brier": float(brier_score_loss(test_fog, probability)),
        }

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "visibility_hourly.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "results",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.input)
    frame["timestamp_utc"] = pd.to_datetime(
        frame["timestamp_utc"], errors="coerce", utc=True
    )

    report = {
        horizon: run_horizon(frame, horizon)
        for horizon in (1, 3, 6)
    }
    (args.output / "visibility_baseline_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

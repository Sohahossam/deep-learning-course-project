import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


VISIBILITY_FEATURES = [
    "visibility_m",
    "isd_wind_speed_mps",
    "isd_temperature_c",
    "isd_dew_point_c",
    "isd_pressure_hpa",
    "isd_dew_point_depression_c",
    "temperature_c",
    "dew_point_c",
    "dew_point_depression_c",
    "pressure_hpa",
    "cloud_fraction",
    "era5_wind_speed_mps",
]
WAVE_FEATURES = [
    "wave_hs_m",
    "wave_mean_period_s",
    "wind_wave_direction_sin",
    "wind_wave_direction_cos",
]
VISIBILITY_HORIZONS = (1, 3, 6)
WAVE_HORIZONS = (1, 2)


def timestamps_ns(values):
    return pd.DatetimeIndex(values).as_unit("ns").asi8


class SequenceForecaster(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, architecture):
        super().__init__()
        recurrent = nn.LSTM if architecture == "lstm" else nn.GRU
        self.encoder = recurrent(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, inputs):
        encoded, _ = self.encoder(inputs)
        return self.head(encoded[:, -1, :])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scale_features(frame, feature_columns, train_mask):
    raw = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    missing = raw.isna().astype(float)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = imputer.fit_transform(raw.loc[train_mask])
    scaler = StandardScaler()
    scaler.fit(imputed)
    scaled = scaler.transform(imputer.transform(raw))
    combined = np.concatenate([scaled, missing.to_numpy()], axis=1)
    preprocessing = {
        "feature_columns": list(feature_columns),
        "imputer_median": imputer.statistics_.astype(float).tolist(),
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "append_missing_indicators": True,
    }
    return combined.astype(np.float32), preprocessing


def save_checkpoint(path, model, architecture, task, preprocessing, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": architecture,
            "task": task,
            "state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "preprocessing": preprocessing,
            **metadata,
        },
        path,
    )


def make_hourly_samples(frame, features, targets, input_steps):
    samples = {}
    step_ns = 60 * 60 * 1_000_000_000
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True).copy()
    frame["_time_ns"] = frame["timestamp_utc"].astype("int64")

    for split_name, group in frame.groupby("split", sort=False):
        group = group.sort_values("timestamp_utc")
        times = timestamps_ns(group["timestamp_utc"])
        row_indices = group.index.to_numpy()
        feature_matrix = features[row_indices]
        split_targets = targets[row_indices]
        lookup = {int(time): idx for idx, time in enumerate(times)}
        x_values = []
        y_values = []
        anchor_times = []
        for idx, time in enumerate(times):
            target_value = split_targets[idx]
            if not np.isfinite(target_value).all():
                continue
            start_time = int(time) - (input_steps - 1) * step_ns
            required_times = [
                start_time + step * step_ns
                for step in range(input_steps)
            ]
            row_indices = [lookup.get(required) for required in required_times]
            if any(row_index is None for row_index in row_indices):
                continue
            x_values.append(feature_matrix[row_indices])
            y_values.append(target_value)
            anchor_times.append(int(time))

        samples[split_name] = (
            np.asarray(x_values, dtype=np.float32).reshape(
                -1, input_steps, features.shape[1]
            ),
            np.asarray(y_values, dtype=np.float32).reshape(
                -1, targets.shape[1]
            ),
            np.asarray(anchor_times, dtype=np.int64),
        )
    return samples


def make_wave_samples(frame, features, targets, input_steps, horizon_steps):
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True)
    timestamps = timestamps_ns(frame["timestamp_utc"])
    values = features
    times_by_split = {
        split: frame.loc[frame["split"] == split, "timestamp_utc"]
        .pipe(timestamps_ns)
        for split in ("train", "validation", "test")
    }
    split_lookup = {}
    for split, split_times in times_by_split.items():
        split_lookup.update({int(time): split for time in split_times})
    row_lookup = {int(time): idx for idx, time in enumerate(timestamps)}
    cadence_ns = 3 * 60 * 60 * 1_000_000_000
    samples = {
        split: {"x": [], "y": [], "time": []}
        for split in ("train", "validation", "test")
    }

    for idx, time in enumerate(timestamps):
        split = split_lookup.get(int(time))
        if split is None:
            continue
        history_times = [
            int(time) - (input_steps - 1 - step) * cadence_ns
            for step in range(input_steps)
        ]
        target_times = [
            int(time) + step * cadence_ns for step in horizon_steps
        ]
        history_indices = [row_lookup.get(t) for t in history_times]
        target_indices = [row_lookup.get(t) for t in target_times]
        if any(value is None for value in history_indices + target_indices):
            continue
        if any(split_lookup.get(t) != split for t in history_times + target_times):
            continue
        samples[split]["x"].append(values[history_indices])
        samples[split]["y"].append(targets[target_indices])
        samples[split]["time"].append(int(time))

    output = {}
    for split, split_samples in samples.items():
        output[split] = (
            np.asarray(split_samples["x"], dtype=np.float32).reshape(
                -1, input_steps, features.shape[1]
            ),
            np.asarray(split_samples["y"], dtype=np.float32).reshape(
                -1, len(horizon_steps), targets.shape[1]
            ),
            np.asarray(split_samples["time"], dtype=np.int64),
        )
    return output


def split_wave_series(frame):
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True).copy()
    first_cut = int(len(frame) * 0.70)
    second_cut = int(len(frame) * 0.85)
    frame["split"] = "test"
    frame.loc[: first_cut - 1, "split"] = "train"
    frame.loc[first_cut : second_cut - 1, "split"] = "validation"
    return frame


def train_model(
    model,
    x_train,
    y_train,
    x_validation,
    y_validation,
    task,
    epochs,
    batch_size,
    learning_rate,
    positive_weight=None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_dataset = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
    )
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    regression_loss = nn.SmoothL1Loss()
    classification_loss = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [positive_weight or 1.0], dtype=torch.float32, device=device
        )
    )
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    patience = 3

    validation_inputs = torch.from_numpy(x_validation).to(device)
    validation_targets = torch.from_numpy(y_validation).to(device)

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            predictions = model(batch_x)
            if task == "visibility":
                loss = regression_loss(
                    predictions[:, :1], batch_y[:, :1]
                ) + 0.5 * classification_loss(
                    predictions[:, 1:2], batch_y[:, 1:2]
                )
            else:
                loss = regression_loss(predictions, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_predictions = model(validation_inputs)
            if task == "visibility":
                val_loss = regression_loss(
                    validation_predictions[:, :1],
                    validation_targets[:, :1],
                ) + 0.5 * classification_loss(
                    validation_predictions[:, 1:2],
                    validation_targets[:, 1:2],
                )
            else:
                val_loss = regression_loss(
                    validation_predictions, validation_targets
                )
        current_loss = float(val_loss.item())
        if current_loss < best_loss:
            best_loss = current_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state")
    model.load_state_dict(best_state)
    model.to(device)
    return model, {"best_validation_loss": best_loss, "best_epoch": best_epoch}


def predict(model, x_values):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        output = model(torch.from_numpy(x_values).to(device)).cpu().numpy()
    return output


def best_f1_threshold(targets, probabilities):
    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, 99),
                np.asarray(probabilities, dtype=float),
            ]
        )
    )
    scores = [
        f1_score(targets, probabilities >= threshold, zero_division=0)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


def validate_visibility_targets(frame):
    """Reject contaminated prepared labels before fitting to them."""
    required = {"timestamp_utc", "split", "visibility_m"}
    required.update(f"visibility_{h}h_m" for h in VISIBILITY_HORIZONS)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing visibility columns: {sorted(missing)}")
    if set(frame["split"]) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test splits")
    ordered = frame.sort_values("timestamp_utc")
    codes = ordered["split"].map({"train": 0, "validation": 1, "test": 2})
    if not codes.is_monotonic_increasing:
        raise ValueError("Visibility split labels are not chronological")
    lookup = frame.set_index("timestamp_utc")
    for h in VISIBILITY_HORIZONS:
        col = f"visibility_{h}h_m"
        origins = frame.loc[frame[col].notna()]
        matches = lookup.reindex(origins["timestamp_utc"] + pd.Timedelta(hours=h))
        same_split = matches["split"].to_numpy() == origins["split"].to_numpy()
        same_value = np.isclose(matches["visibility_m"].to_numpy(float),
                               origins[col].to_numpy(float), rtol=0, atol=1e-6)
        if not np.all(same_split & same_value):
            raise ValueError(f"{h}h targets must match an observed value in the same split")


def fit_visibility_forecasters(
    frame,
    sequence_length,
    epochs,
    batch_size,
    checkpoint_dir,
    seed=42,
):
    frame = frame.loc[
        frame["timestamp_utc"] >= pd.Timestamp("2015-01-01", tz="UTC")
    ].copy().sort_values("timestamp_utc").reset_index(drop=True)
    features = [
        column for column in VISIBILITY_FEATURES if column in frame.columns
    ]
    train_mask = frame["split"].eq("train")
    scaled_features, preprocessing = scale_features(
        frame, features, train_mask
    )
    report = {}

    for horizon in VISIBILITY_HORIZONS:
        target_column = f"visibility_{horizon}h_m"
        if target_column not in frame.columns:
            continue
        numeric_target = pd.to_numeric(
            frame[target_column], errors="coerce"
        ).to_numpy(dtype=float)
        label = (numeric_target < 1000).astype(float)
        target = np.column_stack(
            [
                np.log1p(np.clip(numeric_target, 0, None)),
                label,
            ]
        )
        target[~np.isfinite(numeric_target), :] = np.nan
        split_sequences = make_hourly_samples(
            frame, scaled_features, target, sequence_length
        )

        train_x, train_y, _ = split_sequences["train"]
        val_x, val_y, _ = split_sequences["validation"]
        test_x, test_y, test_times = split_sequences["test"]
        if min(len(train_x), len(val_x), len(test_x)) == 0:
            report[str(horizon)] = {
                "status": "insufficient consecutive windows",
                "samples": {
                    name: len(values[0])
                    for name, values in split_sequences.items()
                },
            }
            continue

        positive_count = int(train_y[:, 1].sum())
        negative_count = len(train_y) - positive_count
        pos_weight = min(
            50.0,
            max(1.0, negative_count / max(positive_count, 1)),
        )
        horizon_report = {
            "samples": {
                name: int(len(values[0]))
                for name, values in split_sequences.items()
            },
            "train_low_visibility_events": positive_count,
            "models": {},
        }

        for architecture in ("lstm", "gru"):
            seed_everything(seed)
            model = SequenceForecaster(
                input_size=scaled_features.shape[1],
                hidden_size=32,
                output_size=2,
                architecture=architecture,
            )
            model, training = train_model(
                model,
                train_x,
                train_y,
                val_x,
                val_y,
                "visibility",
                epochs,
                batch_size,
                0.001,
                positive_weight=pos_weight,
            )
            checkpoint = checkpoint_dir / (
                f"visibility_{horizon}h_{architecture}.pt"
            )
            save_checkpoint(
                checkpoint,
                model,
                architecture,
                "visibility_and_low_visibility",
                preprocessing,
                horizon_hours=horizon,
                sequence_length=sequence_length,
                target_transform="log1p_visibility_m",
                low_visibility_threshold_m=1000,
            )
            val_predictions = predict(model, val_x)
            test_predictions = predict(model, test_x)
            threshold = best_f1_threshold(
                val_y[:, 1], 1 / (1 + np.exp(-val_predictions[:, 1]))
            )
            probabilities = 1 / (1 + np.exp(-test_predictions[:, 1]))
            classes = probabilities >= threshold
            target_visibility = np.expm1(test_y[:, 0])
            predicted_visibility = np.expm1(
                np.clip(test_predictions[:, 0], 0, 20)
            )
            test_low_visibility = test_y[:, 1].astype(int)
            current_visibility_by_time = dict(
                zip(
                    timestamps_ns(frame["timestamp_utc"]),
                    pd.to_numeric(
                        frame["visibility_m"], errors="coerce"
                    ).to_numpy(dtype=float),
                )
            )
            persistence_visibility = np.asarray(
                [
                    current_visibility_by_time.get(int(time), np.nan)
                    for time in test_times
                ],
                dtype=float,
            )
            valid_persistence = np.isfinite(persistence_visibility)
            horizon_report["models"][architecture] = {
                "training": training,
                "checkpoint": checkpoint.name,
                "visibility": {
                    "persistence": {
                        "MAE_m": float(
                            mean_absolute_error(
                                target_visibility[valid_persistence],
                                persistence_visibility[valid_persistence],
                            )
                        ),
                        "RMSE_m": float(
                            np.sqrt(
                                mean_squared_error(
                                    target_visibility[valid_persistence],
                                    persistence_visibility[valid_persistence],
                                )
                            )
                        ),
                        "samples": int(valid_persistence.sum()),
                    },
                    "MAE_m": float(
                        mean_absolute_error(
                            target_visibility[valid_persistence],
                            predicted_visibility[valid_persistence],
                        )
                    ),
                    "RMSE_m": float(
                        np.sqrt(
                            mean_squared_error(
                                target_visibility[valid_persistence],
                                predicted_visibility[valid_persistence],
                            )
                        )
                    ),
                },
                "low_visibility": {
                    "validation_f1_threshold": threshold,
                    "persistence_F1": float(
                        f1_score(
                            test_low_visibility[valid_persistence],
                            persistence_visibility[valid_persistence] < 1000,
                            zero_division=0,
                        )
                    ),
                    "F1": float(
                        f1_score(
                            test_low_visibility[valid_persistence],
                            classes[valid_persistence],
                            zero_division=0,
                        )
                    ),
                    "precision": float(
                        precision_score(
                            test_low_visibility[valid_persistence],
                            classes[valid_persistence],
                            zero_division=0,
                        )
                    ),
                    "recall": float(
                        recall_score(
                            test_low_visibility[valid_persistence],
                            classes[valid_persistence],
                            zero_division=0,
                        )
                    ),
                    "average_precision": float(
                        average_precision_score(
                            test_low_visibility[valid_persistence],
                            probabilities[valid_persistence],
                        )
                    ),
                    "Brier": float(
                        brier_score_loss(
                            test_low_visibility[valid_persistence],
                            probabilities[valid_persistence],
                        )
                    ),
                    "test_events": int(
                        test_low_visibility[valid_persistence].sum()
                    ),
                    "test_samples": int(valid_persistence.sum()),
                },
            }
        report[str(horizon)] = horizon_report

    return report


def fit_wave_forecasters(
    frame,
    sequence_length,
    epochs,
    batch_size,
    checkpoint_dir,
    seed=42,
):
    frame = split_wave_series(frame)
    feature_columns = WAVE_FEATURES
    target_columns = WAVE_FEATURES
    train_mask = frame["split"].eq("train")
    scaled_features, preprocessing = scale_features(
        frame, feature_columns, train_mask
    )
    raw_targets = frame[target_columns].to_numpy(dtype=np.float32)
    horizon_steps = WAVE_HORIZONS
    samples = make_wave_samples(
        frame,
        scaled_features,
        raw_targets,
        sequence_length,
        horizon_steps,
    )

    train_x, train_y, _ = samples["train"]
    val_x, val_y, _ = samples["validation"]
    test_x, test_y, _ = samples["test"]
    target_mean = train_y[:, :, :2].reshape(-1, 2).mean(axis=0)
    target_scale = train_y[:, :, :2].reshape(-1, 2).std(axis=0)
    target_scale[target_scale == 0] = 1

    def scale_wave_targets(values):
        result = values.copy()
        result[:, :, :2] = (
            result[:, :, :2] - target_mean
        ) / target_scale
        return result.reshape(len(result), -1)

    def unscale_predictions(values):
        result = values.reshape(-1, len(horizon_steps), len(target_columns))
        result[:, :, :2] = (
            result[:, :, :2] * target_scale + target_mean
        )
        return result

    train_target_scaled = scale_wave_targets(train_y)
    val_target_scaled = scale_wave_targets(val_y)
    report = {
        "samples": {
            name: int(len(data[0]))
            for name, data in samples.items()
        },
        "input_steps": sequence_length,
        "input_history_hours": sequence_length * 3,
        "forecast_horizons_hours": [steps * 3 for steps in horizon_steps],
        "models": {},
    }
    if min(len(train_x), len(val_x), len(test_x)) == 0:
        return {"status": "insufficient consecutive windows", **report}
    test_times = samples["test"][2]
    wave_row_lookup = {
        int(time): idx for idx, time in enumerate(timestamps_ns(frame["timestamp_utc"]))
    }
    persistence_predictions = np.asarray(
        [
            np.tile(
                raw_targets[wave_row_lookup[int(time)]],
                (len(horizon_steps), 1),
            )
            for time in test_times
        ],
        dtype=np.float32,
    )

    for architecture in ("lstm", "gru"):
        seed_everything(seed)
        model = SequenceForecaster(
            input_size=scaled_features.shape[1],
            hidden_size=32,
            output_size=len(horizon_steps) * len(target_columns),
            architecture=architecture,
        )
        model, training = train_model(
            model,
            train_x,
            train_target_scaled,
            val_x,
            val_target_scaled,
            "waves",
            epochs,
            batch_size,
            0.001,
        )
        checkpoint = checkpoint_dir / f"waves_{architecture}.pt"
        save_checkpoint(
            checkpoint,
            model,
            architecture,
            "wave_multi_horizon",
            preprocessing,
            forecast_horizons_hours=[
                step * 3 for step in horizon_steps
            ],
            sequence_length=sequence_length,
            target_columns=list(target_columns),
            target_scale=target_scale.tolist(),
            target_mean=target_mean.tolist(),
        )
        predicted = unscale_predictions(predict(model, test_x))
        model_report = {"training": training, "horizons": {}}
        for index, steps in enumerate(horizon_steps):
            target = test_y[:, index, :]
            prediction = predicted[:, index, :]
            persistence_prediction = persistence_predictions[:, index, :]
            actual_direction = np.degrees(
                np.arctan2(target[:, 2], target[:, 3])
            ) % 360
            predicted_direction = np.degrees(
                np.arctan2(prediction[:, 2], prediction[:, 3])
            ) % 360
            direction_error = np.abs(
                (predicted_direction - actual_direction + 180) % 360 - 180
            )
            persistence_direction = np.degrees(
                np.arctan2(
                    persistence_prediction[:, 2],
                    persistence_prediction[:, 3],
                )
            ) % 360
            persistence_direction_error = np.abs(
                (persistence_direction - actual_direction + 180) % 360 - 180
            )
            model_report["horizons"][f"{steps * 3}h"] = {
                "persistence": {
                    "significant_wave_height_MAE_m": float(
                        mean_absolute_error(target[:, 0], persistence_prediction[:, 0])
                    ),
                    "mean_wave_period_MAE_s": float(
                        mean_absolute_error(target[:, 1], persistence_prediction[:, 1])
                    ),
                    "wind_wave_direction_circular_MAE_deg": float(
                        persistence_direction_error.mean()
                    ),
                },
                "significant_wave_height": {
                    "MAE_m": float(
                        mean_absolute_error(target[:, 0], prediction[:, 0])
                    ),
                    "RMSE_m": float(
                        np.sqrt(
                            mean_squared_error(target[:, 0], prediction[:, 0])
                        )
                    ),
                },
                "mean_wave_period": {
                    "MAE_s": float(
                        mean_absolute_error(target[:, 1], prediction[:, 1])
                    ),
                    "RMSE_s": float(
                        np.sqrt(
                            mean_squared_error(target[:, 1], prediction[:, 1])
                        )
                    ),
                },
                "wind_wave_direction": {
                    "circular_MAE_deg": float(direction_error.mean()),
                },
            }
        model_report["checkpoint"] = checkpoint.name
        report["models"][architecture] = model_report
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--visibility",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "visibility_hourly.csv",
    )
    parser.add_argument(
        "--waves",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "waverys_hourly.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "results"
        / "person2_forecasts.json",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "models"
        / "person2",
    )
    parser.add_argument("--sequence-length", type=int, default=24)
    parser.add_argument("--wave-sequence-length", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", choices=("both", "visibility", "waves"), default="both")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    seed_everything(args.seed)
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)

    def load_processed_csv(path):
        f = pd.read_csv(path)
        if "timestamp_utc" not in f:
            raise ValueError(f"{path} has no timestamp_utc column; verify that Git LFS "
                             "downloaded the actual CSV rather than a pointer.")
        f["timestamp_utc"] = pd.to_datetime(f["timestamp_utc"], errors="raise", utc=True)
        if f["timestamp_utc"].isna().any() or f["timestamp_utc"].duplicated().any():
            raise ValueError(f"{path} must contain unique, nonmissing UTC timestamps.")
        return f

    report = {
        "method": {
            "architectures": ["LSTM", "GRU"],
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "tasks": args.tasks,
            "torch_version": str(torch.__version__),
            "sequence_length_visibility_hours": args.sequence_length,
            "sequence_length_waves_steps": args.wave_sequence_length,
            "visibility_horizons_hours": list(VISIBILITY_HORIZONS),
            "wave_horizons_hours": [
                step * 3 for step in WAVE_HORIZONS
            ],
            "split_policy": (
                "Chronological train/validation/test. Samples cannot cross "
                "split boundaries or missing time steps. Imputation/scaling "
                "fit on train only."
            ),
            "visibility_label": (
                "Visibility below 1000 m; proxy label, not confirmed fog."
            ),
        },
    }
    if args.tasks in ("visibility", "both"):
        visibility = load_processed_csv(args.visibility)
        validate_visibility_targets(visibility)
        report["visibility"] = fit_visibility_forecasters(
            visibility, args.sequence_length, args.epochs,
            args.batch_size, args.model_dir, seed=args.seed,
        )
    if args.tasks in ("waves", "both"):
        report["waves"] = fit_wave_forecasters(
            load_processed_csv(args.waves), args.wave_sequence_length, args.epochs,
            args.batch_size, args.model_dir, seed=args.seed,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

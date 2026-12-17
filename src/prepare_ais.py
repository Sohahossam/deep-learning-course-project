import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer


REQUIRED_COLUMNS = {
    "vessel_id",
    "trip_id",
    "subtrajectory_id",
    "sequence_index",
    "timestamp_utc",
    "latitude_deg",
    "longitude_deg",
    "speed_over_ground_kn",
    "course_over_ground_deg",
    "reported_heading_deg",
    "navigation_status",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_ais(frame):
    missing_columns = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing AIS columns: {missing_columns}")

    frame = frame.copy()
    frame["timestamp_utc"] = pd.to_datetime(
        frame["timestamp_utc"], errors="coerce", utc=True
    )
    frame["latitude_deg"] = pd.to_numeric(
        frame["latitude_deg"], errors="coerce"
    )
    frame["longitude_deg"] = pd.to_numeric(
        frame["longitude_deg"], errors="coerce"
    )
    frame["speed_over_ground_kn"] = pd.to_numeric(
        frame["speed_over_ground_kn"], errors="coerce"
    )
    frame["course_over_ground_deg"] = pd.to_numeric(
        frame["course_over_ground_deg"], errors="coerce"
    )
    frame["reported_heading_deg"] = pd.to_numeric(
        frame["reported_heading_deg"], errors="coerce"
    )
    frame["navigation_status"] = pd.to_numeric(
        frame["navigation_status"], errors="coerce"
    )
    frame["sequence_index"] = pd.to_numeric(
        frame["sequence_index"], errors="coerce"
    )

    valid = (
        frame["timestamp_utc"].notna()
        & frame["latitude_deg"].between(-90, 90)
        & frame["longitude_deg"].between(-180, 180)
        & frame["sequence_index"].notna()
    )
    frame = frame.loc[valid].copy()
    frame = frame.sort_values(
        ["trip_id", "subtrajectory_id", "sequence_index"]
    ).reset_index(drop=True)

    transformer = Transformer.from_crs(
        "EPSG:4326", "EPSG:32631", always_xy=True
    )
    frame["east_m"], frame["north_m"] = transformer.transform(
        frame["longitude_deg"].to_numpy(),
        frame["latitude_deg"].to_numpy(),
    )
    frame["speed_over_ground_mps"] = (
        frame["speed_over_ground_kn"] * 0.514444
    )

    course_radians = np.radians(frame["course_over_ground_deg"])
    heading_radians = np.radians(frame["reported_heading_deg"])
    frame["course_sin"] = np.sin(course_radians)
    frame["course_cos"] = np.cos(course_radians)
    frame["heading_sin"] = np.sin(heading_radians)
    frame["heading_cos"] = np.cos(heading_radians)

    frame["timestamp_gap_s"] = (
        frame.groupby("subtrajectory_id")["timestamp_utc"].diff()
        .dt.total_seconds()
    )
    frame["position_gap_m"] = np.sqrt(
        frame.groupby("subtrajectory_id")["east_m"].diff().pow(2)
        + frame.groupby("subtrajectory_id")["north_m"].diff().pow(2)
    )
    return frame


def reconstruction_metrics(sparse, complete):
    errors = []
    evaluated_subtrajectories = 0
    final_errors = []

    for subtrajectory_id, complete_group in complete.groupby(
        "subtrajectory_id", sort=False
    ):
        sparse_group = sparse.loc[
            sparse["subtrajectory_id"] == subtrajectory_id
        ]
        if len(sparse_group) < 2:
            continue

        sparse_group = sparse_group.sort_values("sequence_index")
        complete_group = complete_group.sort_values("sequence_index")
        sparse_sequences = sparse_group["sequence_index"].to_numpy()
        complete_sequences = complete_group["sequence_index"].to_numpy()
        missing_mask = ~np.isin(
            complete_sequences, sparse_sequences
        )
        missing_sequences = complete_sequences[missing_mask]
        if not missing_sequences.size:
            continue

        east = np.interp(
            missing_sequences,
            sparse_sequences,
            sparse_group["east_m"].to_numpy(),
        )
        north = np.interp(
            missing_sequences,
            sparse_sequences,
            sparse_group["north_m"].to_numpy(),
        )
        reference = complete_group.loc[
            complete_group["sequence_index"].isin(missing_sequences)
        ].sort_values("sequence_index")
        point_errors = np.sqrt(
            (east - reference["east_m"].to_numpy()) ** 2
            + (north - reference["north_m"].to_numpy()) ** 2
        )
        errors.extend(point_errors.tolist())
        evaluated_subtrajectories += 1

        reconstructed_end = np.array(
            [
                np.interp(
                    complete_group["sequence_index"].iloc[-1],
                    sparse_sequences,
                    sparse_group["east_m"].to_numpy(),
                ),
                np.interp(
                    complete_group["sequence_index"].iloc[-1],
                    sparse_sequences,
                    sparse_group["north_m"].to_numpy(),
                ),
            ]
        )
        reference_end = complete_group[
            ["east_m", "north_m"]
        ].iloc[-1].to_numpy()
        final_errors.append(
            float(np.linalg.norm(reconstructed_end - reference_end))
        )

    if not errors:
        raise ValueError("No reconstructable missing positions found")
    point_errors = np.asarray(errors)
    final_errors = np.asarray(final_errors)
    return {
        "evaluated_subtrajectories": evaluated_subtrajectories,
        "evaluated_missing_points": int(len(point_errors)),
        "ADE_m": float(point_errors.mean()),
        "RMSE_m": float(np.sqrt(np.mean(np.square(point_errors)))),
        "P90_ADE_m": float(np.percentile(point_errors, 90)),
        "FDE_m": float(final_errors.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--downloads",
        type=Path,
        default=Path(r"C:\Users\Nour1212\Downloads"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "data"
            / "processed"
            / "ais"
        ),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    training_path = args.downloads / "training_trajectories.csv"
    sparse_path = args.downloads / "test_trajectories_sparse.csv"
    complete_path = args.downloads / "test_trajectories_complete.csv"
    for path in (training_path, sparse_path, complete_path):
        if not path.exists():
            raise FileNotFoundError(path)

    training = clean_ais(pd.read_csv(training_path))
    sparse = clean_ais(pd.read_csv(sparse_path))
    complete = clean_ais(pd.read_csv(complete_path))
    metrics = reconstruction_metrics(sparse, complete)

    training.to_parquet(args.output / "training_ais.parquet", index=False)
    sparse.to_parquet(args.output / "test_sparse.parquet", index=False)
    complete.to_parquet(args.output / "test_complete.parquet", index=False)

    source_files = [
        {
            "file_name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in (training_path, sparse_path, complete_path)
    ]
    manifest = {
        "source_id": "antwerp_ais_trajectories",
        "provider": "Mendeley Data Antwerp AIS",
        "station_or_region": "Antwerp, Belgium",
        "coverage": ["2023-12-31", "2024-01-24"],
        "coordinate_reference": "EPSG:32631",
        "training": {
            "rows": int(len(training)),
            "trips": int(training["trip_id"].nunique()),
            "vessels": int(training["vessel_id"].nunique()),
            "subtrajectories": int(training["subtrajectory_id"].nunique()),
        },
        "sparse_test": {
            "rows": int(len(sparse)),
            "trips": int(sparse["trip_id"].nunique()),
            "vessels": int(sparse["vessel_id"].nunique()),
            "subtrajectories": int(sparse["subtrajectory_id"].nunique()),
        },
        "complete_test": {
            "rows": int(len(complete)),
            "trips": int(complete["trip_id"].nunique()),
            "vessels": int(complete["vessel_id"].nunique()),
            "subtrajectories": int(complete["subtrajectory_id"].nunique()),
        },
        "overlap": {
            "training_sparse_vessels": int(
                len(set(training["vessel_id"]) & set(sparse["vessel_id"]))
            ),
            "training_complete_vessels": int(
                len(set(training["vessel_id"]) & set(complete["vessel_id"]))
            ),
            "sparse_complete_trips": int(
                len(set(sparse["trip_id"]) & set(complete["trip_id"]))
            ),
            "sparse_complete_subtrajectories": int(
                len(set(sparse["subtrajectory_id"])
                    & set(complete["subtrajectory_id"]))
            ),
        },
        "files": source_files,
    }
    (args.output / "ais_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    (args.output / "reconstruction_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"manifest": manifest, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()

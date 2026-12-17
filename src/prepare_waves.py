import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wind_wave_direction_features(degrees):
    radians = np.radians(degrees)
    return np.sin(radians), np.cos(radians)


def prepare_waves(nc_path, output_dir, latitude=31.2, longitude=30.0):
    ds = xr.open_dataset(nc_path)
    available = {"VHM0", "VTM02", "VMDR_WW"}
    missing_variables = sorted(available.difference(ds.data_vars))
    if missing_variables:
        ds.close()
        raise ValueError(f"Missing WAVERYS variables: {missing_variables}")

    point = ds[["VHM0", "VTM02", "VMDR_WW"]].sel(
        latitude=latitude,
        longitude=longitude,
        method="nearest",
    )
    actual_latitude = float(point.latitude.values)
    actual_longitude = float(point.longitude.values)
    frame = point.to_dataframe().reset_index()
    frame["timestamp_utc"] = pd.to_datetime(
        frame["time"], errors="coerce", utc=True
    )
    frame = frame.rename(
        columns={
            "VHM0": "wave_hs_m",
            "VTM02": "wave_mean_period_s",
            "VMDR_WW": "wind_wave_direction_deg",
        }
    )
    frame["wind_wave_direction_sin"], frame["wind_wave_direction_cos"] = (
        wind_wave_direction_features(frame["wind_wave_direction_deg"])
    )
    frame = frame[
        [
            "timestamp_utc",
            "wave_hs_m",
            "wave_mean_period_s",
            "wind_wave_direction_deg",
            "wind_wave_direction_sin",
            "wind_wave_direction_cos",
        ]
    ].sort_values("timestamp_utc")

    timestamp_gaps = frame["timestamp_utc"].diff().dropna()
    summary = {
        "rows": int(len(frame)),
        "date_range": {
            "start": frame["timestamp_utc"].min().isoformat(),
            "end": frame["timestamp_utc"].max().isoformat(),
        },
        "selected_grid_point": {
            "latitude": actual_latitude,
            "longitude": actual_longitude,
        },
        "cadence_hours": float(timestamp_gaps.mode().iloc[0].total_seconds() / 3600),
        "missing_fraction": {
            column: float(frame[column].isna().mean())
            for column in frame.columns
            if column != "timestamp_utc"
        },
        "quantiles": {
            column: {
                str(q): float(frame[column].quantile(q))
                for q in (0, 0.25, 0.5, 0.75, 1)
            }
            for column in ("wave_hs_m", "wave_mean_period_s")
        },
        "source": {
            "file_name": nc_path.name,
            "sha256": sha256(nc_path),
            "size_bytes": nc_path.stat().st_size,
            "provider": "Copernicus Marine Service - WAVERYS",
            "product_id": "GLOBAL_MULTIYEAR_WAV_001_032",
            "dataset_id": ds.attrs.get("subset:datasetId"),
            "source_url": (
                "https://data.marine.copernicus.eu/product/"
                "GLOBAL_MULTIYEAR_WAV_001_032/services"
            ),
            "variable_definitions": {
                "VHM0": "significant wave height in metres",
                "VTM02": "mean period Tm02 in seconds",
                "VMDR_WW": "mean wind-wave direction in degrees",
            },
        },
    }
    ds.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "waverys_hourly.csv", index=False)
    (output_dir / "waverys_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return frame, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=(
            Path(r"C:\Users\Nour1212\Downloads")
            / "cmems_mod_glo_wav_my_0.2deg_PT3H-i_1797499880856.nc"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "processed",
    )
    args = parser.parse_args()
    frame, summary = prepare_waves(args.input, args.output)
    print(
        f"Processed {len(frame)} WAVERYS rows at "
        f"{summary['selected_grid_point']}"
    )


if __name__ == "__main__":
    main()

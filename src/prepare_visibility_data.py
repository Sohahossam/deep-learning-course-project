import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def composite_first(value, scale=1.0, missing_values=(9999, 99999, 999999)):
    if pd.isna(value):
        return np.nan
    parts = str(value).split(",")
    if not parts:
        return np.nan
    try:
        parsed = int(parts[0])
    except ValueError:
        return np.nan
    if parsed in missing_values:
        return np.nan
    return parsed * scale


def parse_temperature(value):
    if pd.isna(value):
        return np.nan
    text = str(value).replace(",", ".")
    parts = text.split(".")
    try:
        parsed = int(parts[0])
    except ValueError:
        return np.nan
    if parsed in (-9999, 9999):
        return np.nan
    return parsed / 10.0


def parse_wind_direction(value):
    return composite_first(value, missing_values=(999,))


def parse_wind_speed(value):
    if pd.isna(value):
        return np.nan
    parts = str(value).split(",")
    if len(parts) < 4:
        return np.nan
    try:
        speed = int(parts[3])
    except ValueError:
        return np.nan
    if speed in (9999,):
        return np.nan
    return speed / 10.0


def read_isd_csv(path):
    frame = pd.read_csv(path, low_memory=False)
    required = {"DATE", "VIS", "WND", "TMP", "DEW", "SLP"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing ISD columns: {missing}")
    frame["timestamp_utc"] = pd.to_datetime(frame["DATE"], errors="coerce", utc=True)
    frame["visibility_m"] = frame["VIS"].map(
        lambda value: composite_first(value, missing_values=(999999,))
    )
    frame["wind_direction_deg"] = frame["WND"].map(parse_wind_direction)
    frame["wind_speed_mps"] = frame["WND"].map(parse_wind_speed)
    frame["temperature_c"] = frame["TMP"].map(parse_temperature)
    frame["dew_point_c"] = frame["DEW"].map(parse_temperature)
    frame["pressure_hpa"] = frame["SLP"].map(
        lambda value: composite_first(value, scale=0.1, missing_values=(99999,))
    )
    frame["dew_point_depression_c"] = (
        frame["temperature_c"] - frame["dew_point_c"]
    )
    frame["source_report_type"] = frame.get("REPORT_TYPE")

    numeric = [
        "visibility_m",
        "wind_direction_deg",
        "wind_speed_mps",
        "temperature_c",
        "dew_point_c",
        "pressure_hpa",
        "dew_point_depression_c",
    ]
    cleaned = frame[
        ["timestamp_utc", "source_report_type"] + numeric
    ].dropna(subset=["timestamp_utc"])
    cleaned = cleaned.rename(
        columns={
            "wind_direction_deg": "isd_wind_direction_deg",
            "wind_speed_mps": "isd_wind_speed_mps",
            "temperature_c": "isd_temperature_c",
            "dew_point_c": "isd_dew_point_c",
            "pressure_hpa": "isd_pressure_hpa",
            "dew_point_depression_c": "isd_dew_point_depression_c",
        }
    )
    return cleaned


def load_isd(downloads_dir):
    frames = []

    direct = downloads_dir / "62318099999.csv"
    if direct.exists():
        frames.append(read_isd_csv(direct))

    archive = downloads_dir / "csv.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as zipped:
            for name in sorted(zipped.namelist()):
                if name.lower().endswith(".csv"):
                    with zipped.open(name) as file:
                        frame = pd.read_csv(file, low_memory=False)
                    temp_path = downloads_dir / f".{Path(name).name}"
                    frame.to_csv(temp_path, index=False)
                    try:
                        frames.append(read_isd_csv(temp_path))
                    finally:
                        temp_path.unlink(missing_ok=True)

    if not frames:
        raise FileNotFoundError("No ISD CSV or csv.zip found")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["timestamp_utc", "source_report_type"])

    preferred = combined["source_report_type"].fillna("")
    combined["_report_priority"] = np.where(
        preferred.str.startswith("FM-15"), 0, 1
    )
    combined = combined.sort_values(
        ["timestamp_utc", "_report_priority", "source_report_type"]
    )
    hourly = (
        combined.groupby("timestamp_utc", as_index=False)
        .agg(
            visibility_m=("visibility_m", "median"),
            isd_wind_direction_deg=("isd_wind_direction_deg", "median"),
            isd_wind_speed_mps=("isd_wind_speed_mps", "median"),
            isd_temperature_c=("isd_temperature_c", "median"),
            isd_dew_point_c=("isd_dew_point_c", "median"),
            isd_pressure_hpa=("isd_pressure_hpa", "median"),
            isd_dew_point_depression_c=("isd_dew_point_depression_c", "median"),
            observation_count=("visibility_m", "count"),
        )
    )
    return hourly


def load_era5(downloads_dir):
    era5 = downloads_dir / "ERA5.zip"
    if not era5.exists():
        return None

    with zipfile.ZipFile(era5) as zipped:
        surface_name = next(
            name for name in zipped.namelist()
            if name.endswith(".csv") and "sfc" in name.lower()
        )
        wave_name = None
        for name in zipped.namelist():
            if not name.endswith(".csv"):
                continue
            with zipped.open(name) as candidate:
                header = candidate.readline().decode("utf-8", errors="ignore")
            if "mwd" in header and "swh" in header:
                wave_name = name
                break
        with zipped.open(surface_name) as file:
            surface = pd.read_csv(file)
        wave = None
        if wave_name is not None:
            with zipped.open(wave_name) as file:
                wave = pd.read_csv(file)

    surface["timestamp_utc"] = pd.to_datetime(
        surface["valid_time"], errors="coerce", utc=True
    )
    surface["temperature_c"] = surface["t2m"] - 273.15
    surface["dew_point_c"] = surface["d2m"] - 273.15
    surface["dew_point_depression_c"] = (
        surface["temperature_c"] - surface["dew_point_c"]
    )
    surface["pressure_hpa"] = surface["msl"] / 100.0
    surface["cloud_fraction"] = surface["tcc"].clip(0, 1)
    surface["era5_wind_speed_mps"] = np.sqrt(
        surface["u10"].pow(2) + surface["v10"].pow(2)
    )
    surface["era5_wind_direction_deg"] = (
        np.degrees(np.arctan2(surface["u10"], surface["v10"])) + 180
    ) % 360

    surface = surface[
        [
            "timestamp_utc",
            "temperature_c",
            "dew_point_c",
            "dew_point_depression_c",
            "pressure_hpa",
            "cloud_fraction",
            "era5_wind_speed_mps",
            "era5_wind_direction_deg",
        ]
    ]

    if wave is None:
        wave_missing_fraction = {}
    else:
        wave_columns = [
            column for column in ("mwd", "mwp", "swh") if column in wave
        ]
        wave_missing_fraction = (
            wave[wave_columns].isna().all().to_dict() if wave_columns else {}
        )
    return surface, wave_missing_fraction


def load_waverys(processed_dir):
    wave_path = processed_dir / "waverys_hourly.csv"
    if not wave_path.exists():
        return None
    frame = pd.read_csv(wave_path)
    frame["timestamp_utc"] = pd.to_datetime(
        frame["timestamp_utc"], errors="coerce", utc=True
    )
    return frame


def chronological_splits(frame):
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True)
    train_end = int(len(frame) * 0.70)
    validation_end = int(len(frame) * 0.85)
    frame["split"] = "test"
    frame.loc[:train_end - 1, "split"] = "train"
    frame.loc[train_end:validation_end - 1, "split"] = "validation"
    return frame


def build_targets(frame):
    frame = frame.sort_values("timestamp_utc").copy()
    frame["visibility_m"] = pd.to_numeric(frame["visibility_m"], errors="coerce")
    for horizon in (1, 3, 6):
        future_visibility = frame["visibility_m"].shift(-horizon)
        future_timestamp = frame["timestamp_utc"].shift(-horizon)
        valid_horizon = (
            future_timestamp - frame["timestamp_utc"]
            == pd.Timedelta(hours=horizon)
        )
        if "split" in frame:
            valid_horizon &= frame["split"].eq(frame["split"].shift(-horizon))
        frame[f"visibility_{horizon}h_m"] = future_visibility.where(
            valid_horizon
        )
        target = frame[f"visibility_{horizon}h_m"]
        frame[f"low_visibility_{horizon}h"] = target.lt(1000).where(
            target.notna()
        )
    frame["low_visibility_current"] = frame["visibility_m"].lt(1000).where(
        frame["visibility_m"].notna()
    )
    return frame


def write_eda(frame, output_dir):
    observed_visibility = frame["visibility_m"].dropna()
    timestamp_gaps = frame["timestamp_utc"].sort_values().diff().dropna()
    valid_hours = timestamp_gaps[timestamp_gaps == pd.Timedelta(hours=1)]
    yearly_rows = (
        frame.assign(year=frame["timestamp_utc"].dt.year)
        .groupby("year", as_index=False)
        .agg(
            observations=("timestamp_utc", "size"),
            valid_visibility=("visibility_m", "count"),
            low_visibility=(
                "low_visibility_current",
                "sum",
            ),
        )
    )
    yearly_rows.to_csv(output_dir / "eda_yearly.csv", index=False)
    timestamps_without_timezone = frame["timestamp_utc"].dt.tz_convert(None)
    monthly_rows = (
        frame.assign(month=timestamps_without_timezone.dt.to_period("M").astype(str))
        .groupby("month", as_index=False)
        .agg(
            observations=("timestamp_utc", "size"),
            valid_visibility=("visibility_m", "count"),
            low_visibility=("low_visibility_current", "sum"),
        )
    )
    monthly_rows.to_csv(output_dir / "eda_monthly.csv", index=False)
    data = {
        "rows": int(len(frame)),
        "date_range": {
            "start": frame["timestamp_utc"].min().isoformat(),
            "end": frame["timestamp_utc"].max().isoformat(),
        },
        "unique_timestamps": int(frame["timestamp_utc"].nunique()),
        "duplicate_timestamps": int(frame["timestamp_utc"].duplicated().sum()),
        "visibility_missing_fraction": float(
            frame["visibility_m"].isna().mean()
        ),
        "visibility_quantiles_m": {
            str(q): float(observed_visibility.quantile(q))
            for q in (0, 0.25, 0.5, 0.75, 0.95, 1)
        },
        "low_visibility_threshold_m": 1000,
        "low_visibility_observation_count": int(
            frame["low_visibility_current"].sum()
        ),
        "consecutive_hour_gaps": int(
            (timestamp_gaps == pd.Timedelta(hours=1)).sum()
        ),
        "non_hourly_gaps": int(
            (timestamp_gaps != pd.Timedelta(hours=1)).sum()
        ),
        "hourly_continuity_fraction": float(
            len(valid_hours) / len(timestamp_gaps)
        ),
        "split_counts": frame["split"].value_counts().to_dict(),
        "split_low_visibility_counts": {
            str(key): int(value)
            for key, value in frame.groupby("split")[
                "low_visibility_current"
            ].sum().items()
        },
        "missing_fraction": {
            column: float(value)
            for column, value in frame.isna().mean().to_dict().items()
            if column not in ("timestamp_utc",)
        },
    }
    (output_dir / "eda_summary.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )


def describe_source_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "file_name": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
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
        default=Path(__file__).resolve().parents[1] / "data" / "processed",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    isd = load_isd(args.downloads)
    era5_result = load_era5(args.downloads)
    if era5_result is None:
        era5 = None
        wave_status = {"ERA5_wave_available": False}
    else:
        era5, wave_missing_fraction = era5_result
        wave_status = {
            "ERA5_wave_available": not all(wave_missing_fraction.values()),
            "ERA5_wave_missing_fraction": wave_missing_fraction,
        }

    if era5 is not None:
        combined = isd.merge(era5, on="timestamp_utc", how="left")
    else:
        combined = isd

    waverys = load_waverys(args.output)
    if waverys is not None:
        combined = combined.merge(
            waverys,
            on="timestamp_utc",
            how="left",
            validate="one_to_one",
        )
    ais_manifest_path = args.output / "ais" / "ais_manifest.json"
    ais_manifest = None
    if ais_manifest_path.exists():
        ais_manifest = json.loads(ais_manifest_path.read_text(encoding="utf-8"))
    ais_status = "processed" if ais_manifest is not None else "not_provided"

    combined = chronological_splits(combined)
    combined = build_targets(combined)
    combined.to_csv(args.output / "visibility_hourly.csv", index=False)
    split_manifest = (
        combined.groupby("split")["timestamp_utc"]
        .agg(["count", "min", "max"])
        .reset_index()
    )
    split_manifest.to_csv(args.output / "split_manifest.csv", index=False)
    write_eda(combined, args.output)
    (args.output / "data_provenance.json").write_text(
        json.dumps(
            {
                "isd_sources": ["62318099999.csv", "csv.zip"],
                "era5_source": "ERA5.zip",
                "waverys_source": (
                    "cmems_mod_glo_wav_my_0.2deg_PT3H-i_1797499880856.nc"
                    if waverys is not None
                    else None
                ),
                "antwerp_ais_status": ais_status,
                "observed_or_simulated": "observed",
                "station_id": "62318099999",
                "station_name": "ALEXANDRIA INTERNATIONAL, EG",
                "split_method": "chronological 70/15/15",
                "low_visibility_threshold_m": 1000,
                "low_visibility_label_note": (
                    "Visibility below threshold only; not a meteorological fog "
                    "event label because present-weather codes are not verified."
                ),
                **wave_status,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    source_files = []
    for file_name in ("62318099999.csv", "csv.zip", "ERA5.zip"):
        source_path = args.downloads / file_name
        if source_path.exists():
            source_files.append(describe_source_file(source_path))
    (args.output / "source_manifest.json").write_text(
        json.dumps(
            {
                "provided_to_workspace_date": "2026-12-17",
                "source_version": "Not specified in supplied files",
                "license_review": (
                    "Provider reuse and redistribution terms have not been "
                    "independently verified."
                ),
                "sources": [
                    {
                        "source_id": "noaa_isd_alexandria",
                        "source_type": "observed_station_data",
                        "provider": "NOAA NCEI Integrated Surface Database",
                        "url": (
                            "https://www.ncei.noaa.gov/products/"
                            "land-based-station/integrated-surface-database"
                        ),
                        "station_id": "62318099999",
                        "coverage": [
                            "2001-01-01/2001-12-31",
                            "2015-01-01/2024-12-23",
                        ],
                        "files": [
                            item for item in source_files
                            if item["file_name"] in (
                                "62318099999.csv",
                                "csv.zip",
                            )
                        ],
                    },
                    {
                        "source_id": "era5_atmosphere_and_waves",
                        "source_type": "gridded_reanalysis",
                        "provider": "Copernicus Climate Change Service",
                        "url": (
                            "https://cds.climate.copernicus.eu/datasets/"
                            "reanalysis-era5-single-levels"
                        ),
                        "coverage": ["2015-01-01/2025-12-31"],
                        "wave_fields_available": wave_status.get(
                            "ERA5_wave_available", False
                        ),
                        "files": [
                            item for item in source_files
                            if item["file_name"] == "ERA5.zip"
                        ],
                    },
                    {
                        "source_id": "waverys_alexandria",
                        "source_type": "gridded_reanalysis",
                        "provider": "Copernicus Marine Service",
                        "url": (
                            "https://data.marine.copernicus.eu/product/"
                            "GLOBAL_MULTIYEAR_WAV_001_032/services"
                        ),
                        "coverage": ["2015-01-01/2024-12-23"],
                        "cadence": "3-hourly",
                        "selected_grid_point": [
                            31.200000762939453,
                            29.99999237060547,
                        ],
                    },
                    {
                        "source_id": "antwerp_ais",
                        "source_type": "observed_traffic_trajectories",
                        "status": ais_status,
                        "summary": ais_manifest,
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"Processed {len(combined)} hourly rows; "
        f"output: {args.output}"
    )


if __name__ == "__main__":
    main()

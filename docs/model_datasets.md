# Datasets actually used
The implementation manual lists candidate datasets for the larger project.
The experiments below used a narrower set. Alexandria weather and Antwerp
vessel observations belong to different experiments and were not fused.

| Code / experiment | Actual inputs and coverage | Use |
|---|---|---|
| `src/run_visibility_study.py` (station-only MLP and 3 baselines) | [NOAA ISD Global Hourly](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database), station Alexandria International **62318099999**, annual files indexed 2015–2024; 67,415 unique timestamps before target eligibility | Model inputs are station visibility, wind speed, temperature, dew point, pressure, and dew-point depression at issuance and exact lags. The target is observed visibility at 1, 3, or 6 hours. No ERA5, WAVERYS, AIS, or image input in this study. |
| `src/train_forecasters.py`, visibility LSTM/GRU | `visibility_hourly.csv` (pinned prepared file from branch commit `841dfd5`), NOAA ISD Alexandria station measurements joined to [ERA5 single-level reanalysis](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) covariates. The trainer excludes observations before 2015. | 24 consecutive hourly inputs per sample. Forecasts 1/3/6 h visibility and the below-1,000 m event proxy. Only the feature names declared by the trainer are used: station columns plus ERA5 temperature, dew point, dew-point depression, pressure, cloud fraction and wind speed. No WAVERYS columns in this model. |
| `src/train_forecasters.py`, wave LSTM/GRU | `waverys_hourly.csv`, [Copernicus Marine WAVERYS](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_WAV_001_032/description), one Alexandria-area offshore cell (31.20°N, 30.00°E), 29,153 three-hour records from 2015-01-01 21:00 to 2024-12-23 21:00 UTC | Predicts significant wave height, mean period and wind-wave direction at 3/6 h. Direction is encoded as sine and cosine. WAVERYS is gridded reanalysis, not a physical buoy measurement. |
| `notebooks/Person3_Maritime_Engineering.ipynb`, cleaning and wind-load case study | [Antwerp AIS, Rotsides et al., v1](https://doi.org/10.17632/smb56stcdx.1), `training_trajectories.csv` with 884,044 records collected Dec 31, 2023–Jan 24, 2024; separate notebook input `antwerp_wind_era5.csv`, labelled as ERA5 and containing UTC time, wind speed and wind direction | AIS supplies vessel speed and heading. The notebook retrospectively joins the nearest wind record within 30 minutes, computes apparent wind, and applies illustrative windage coefficients. Saved notebook output reports 884,044 wind matches and 875,311 valid force-input rows. These are pipeline counts, not accuracy or safety metrics. |
| Same notebook, wave and vessel checks | The same WAVERYS CSV feeds wave diagnostics. The notebook's separate roll/pitch/heave demo uses synthetic sinusoidal forcing and an assumed KVLCC2 reference hull. | WAVERYS is used for wave parameters and linear-theory particle kinematics. The motion demo is not a model trained on WAVERYS or validated against tanker motion measurements. |
| Existing separate AIS gap-interpolation baseline | Antwerp AIS sparse test `test_trajectories_sparse.csv` and complete test `test_trajectories_complete.csv` | Held-out interpolation pairs used by `src/prepare_ais.py`, not by the neural forecasters. In the new notebook they are previewed, not training inputs to the wind-load analysis. |

## Reproduce the deep-learning inputs
Run `python src/fetch_sequence_inputs.py` from the project root to retrieve
the two pinned prepared files. The function checks the LFS SHA-256 values.
The station-only path is separate: `python src/run_visibility_study.py --download`
gets NOAA annual files directly. See the repository README for commands and
each results folder for its counts and seed outputs.

## Run the Person 3 notebook
1. Install `requirements-person3.txt`. Open the notebook with a Jupyter kernel.
   The default project root is the repository root; use `MARITIME_PROJECT_ROOT`
   if launching elsewhere.
2. Place the exact Antwerp training CSV and the team's exact wind CSV in
   `data/raw/`. The Antwerp source offers the observed records directly.
   The notebook preview and saved outputs identify the wind file, but it was
   not in this handoff or in the checked public branches. Its exact retrieval
   settings, spatial selection and checksum remain unverified. Do not replace
   it with the Alexandria ERA5 CSV. The full AIS–wind join requires this file.
3. The notebook looks for `data/raw/waverys_hourly.csv`. Copy the verified
   `data/sequence-inputs/waverys_hourly.csv` there after fetching it. The AIS test
   CSVs and inventory figures are optional for the wind analysis.
4. Treat HYCOM and publisher cells as exploration that needs network access.
   The final saved HYCOM local-slice check found no valid surface-current values
   on the inspected slice. No current forcing was validated or integrated.
5. The nearest-time wind match can use a later weather value, and the
   illustrative projected areas and drag coefficients are not vessel
   measurements. A [published mooring study](https://doi.org/10.3390/jmse11091649)
   is a reference comparison under different conditions; total mooring loads
   are not pure wind forces. Do not treat the quarantined manual coefficients
   as validation.

The Git notebook clears stored output, moves dependency installation out of
the notebook, and uses a portable root. It preserves the analysis code and
does not overwrite the earlier physics notebook. AIS vessel records and
generated large CSVs are not redistributed in the ZIP. Perception datasets,
bathymetry, and full navigation safety evaluation remain proposed, not part of
any reported training run.

## Checked on the supplied notebook
Original cells 10–12 and 39–42 were rerun on the checksum-matched public AIS and
WAVERYS files, with a temporary working folder. AIS cleaning reproduced
884,044 rows, 6,657 unavailable speed marks, and 3 suspicious-speed marks; no
rows were removed. The standalone synthetic motion block produced 1,200
samples; the wave derivations used 29,153 records. Counts, input hashes and
scope are saved in `results/person3_notebook_audit.json`. The Antwerp wind
join remains evidenced only by the notebook's saved output.

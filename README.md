# deep-learning-course-project
Deep Learning course project — code, experiments, and results.

## Visibility data pipeline

The current implementation combines NOAA ISD observations for Alexandria with
ERA5 surface reanalysis. It also adds the 1-hour, 3-hour and 6-hour visibility
targets and chronological train/validation/test splits.

Person 1's scoped literature review, research gap, questions, hypotheses, and
data limitations are in `docs\person1_literature_review.md`.

### Run

```powershell
python src\prepare_visibility_data.py
python src\baseline_visibility.py
python -m unittest discover -s tests -v
```

Expected outputs are written to `data\processed`:

- `visibility_hourly.csv`
- `split_manifest.csv`
- `eda_summary.json`
- `eda_yearly.csv` and `eda_monthly.csv`
- `data_provenance.json`
- `source_manifest.json` with source coverage and SHA-256 checksums

The baseline compares persistence with Ridge/logistic models for station-only
and station-plus-ERA5 features. Results are saved in
`results\visibility_baseline_metrics.json`. The sub-1000 m outcome is named
low visibility, not confirmed fog, until ISD weather codes are validated.

WAVERYS extraction is available with:

```powershell
python src\prepare_waves.py
```

It creates `data\processed\waverys_hourly.csv` and a data-quality summary.

Antwerp AIS cleaning and reconstruction baseline:

```powershell
python src\prepare_ais.py
```

It creates cleaned Parquet files and reconstruction metrics under
`data\processed\ais`.

Source and processed CSV data are stored with Git LFS. Run
`git lfs pull` after cloning to download the large CSV files.

## Person 2 forecasting models

Train LSTM and GRU models for 1-, 3-, and 6-hour low-visibility/visibility
forecasting, plus 3- and 6-hour wave forecasts:

```powershell
python src\train_forecasters.py
```

Metrics are written to `results\person2_forecasts.json`. Scalers are fitted on
training data only, and sequence windows do not cross split boundaries or
missing timestamps. Trained model checkpoints are saved under
`models\person2`.

See `docs\person2_forecasting_results.md` for the first test-set results and
limitations.

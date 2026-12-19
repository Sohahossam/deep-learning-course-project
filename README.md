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

## Reproduce the completed NOAA-only deep-learning study

This experiment is separate from the historical station-plus-ERA5 baseline in
`results/visibility_baseline_metrics.json`. It benchmarks a three-hidden-layer
MLP, a current-only MLP ablation, persistence, lagged Ridge and lagged boosted
trees on the **same held-out origin/target pairs** at 1, 3 and 6 hours. The
measured result is that persistence wins overall MAE at each horizon and boosted
trees win RMSE. See [study notes](docs/visibility_completion.md) for the limits.

Run from the repository root in Python 3.12:

```text
python -m pip install -r requirements-visibility-study.txt
python src/run_visibility_study.py --download
python src/plot_visibility_study.py
python paper/make_evidence.py
python -m unittest discover -s tests -p test_visibility_study.py -v
```

Use `--cache PATH` to reuse the annual NOAA CSVs and `--output PATH` for a
separate run. The download is about 30 MB. For stable numerical runs set
`OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` in your shell.
Metrics, station-file checksums and split coverage are in
`results/noaa_study/metrics.json`; `table.csv` contains the full comparison.
The plot command recreates both figure files. The original all-module tests
also require the dependencies in `requirements.txt`.

The editable paper is in `paper/`. Its prepared result inputs are included.
Compile from that directory with a LaTeX installation, or import the project
into Overleaf. The draft reconstructs the supplied course PDF layout in LaTeX; move it into the
official editable course template if it is provided and complete the confirmed author information before
submitting. The original paper template was not available in this checkout.

See [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) for the report, talk, and course handoff.

## Reproduce the recurrent visibility and wave benchmarks

The LSTM/GRU implementation was selectively integrated from forecasting commit
`841dfd57fc5d154d3f37040f52292c4f704e6c85`; the rest of that branch,
including its raw data, is not copied. `--seed` now controls each model's
initialization and data shuffling, and visibility targets are checked against
exact UTC times, observations, and split boundaries before fitting.

Install Python 3.12, Git LFS, the requirements, and PyTorch. The reference
run used PyTorch 2.5.1 CPU. The input helper retrieves exactly the two
checksum-pinned prepared CSV files from the existing public source branch.

```powershell
python -m pip install -r requirements-visibility-study.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu"
python src/fetch_sequence_inputs.py
foreach ($seed in 17,42,73) {
  python src/train_forecasters.py --visibility data/sequence-inputs/visibility_hourly.csv --waves data/sequence-inputs/waverys_hourly.csv --epochs 8 --threads 2 --seed $seed --output "results/sequence/seed_$seed.json" --model-dir "models/sequence/$seed"
}
python paper/make_sequence_evidence.py
```

Install the legacy module dependencies with `python -m pip install -r requirements.txt`
before running `python -m unittest discover -s tests -v`. The paper, source
ZIP, existing benchmark figures and separate recurrent result tables are
included. The optional checkpoint archive is not a Git dependency: only
load checkpoints from a trusted source, using `torch.load(..., weights_only=True)`.
The LSTM/GRU and MLP results use different eligible cohorts and must not be
compared across their tables. No integrated navigation-safety claim is made.

## Dataset provenance and Person 3 notebook

See [Datasets actually used](docs/model_datasets.md) for the exact inputs of
the NOAA-only MLP, the visibility and wave LSTM/GRUs, and the separate
[Person 3 engineering notebook](notebooks/Person3_Maritime_Engineering.ipynb).
The notebook needs `requirements-person3.txt`; the Antwerp ERA5 wind
extract is a separate required input for the wind join.

# Evidence and analysis

Run from the parent of this directory using Python 3.12. This directory belongs to the full code archive.

## Rebuild the tables and figures from saved results

```sh
python -m pip install numpy==2.3.5 matplotlib==3.10.8
python analysis/build_evidence.py
```

This checks model aggregates against the recorded table and sequence summary, then writes five LaTeX table bodies and two PDF figures under tables/ and figures/. No downloaded observations are needed for this step. The file timestamps and PDF metadata can vary.

## How to trace a claim

| Evidence | Location within analysis/ |
| --- | --- |
| Station source URLs, checksums, splits, test times, tuning and per-seed scores | records/metrics.json |
| Station model comparison | records/table.csv |
| Wave coordinates, data range and missing values | records/waverys_summary.json |
| Recurrent scores, positive counts, thresholds, selected epochs and validation losses | records/sequence/seed_*.json |
| Recurrent aggregation and checkpoint hashes | records/sequence/summary.json and checkpoints_manifest.json |
| Reproduction evidence and test output | records/verification.json and records/tests.txt |
| Tanker example and archived Antwerp interpolation | records/physics_model_results.json and records/reconstruction_metrics.json |
| Input checks, split coverage, missingness and frequent readings | derived/input_audit.json |
| Paired intervals, unchanged observations, error shares and endpoint strata | derived/station_diagnostics.json |
| Error by observed initial visibility, pooled by case count | derived/origin_groups.json |
| Lagged minus current MLP differences and training-rate reference scores | derived/ablation.json and derived/brier_reference.json |

## Analysis choices

The station comparison uses observed visibility at both ends on the same eligible rows. Each seed contributes equally to a neural mean. The reported spread uses the sample standard deviation across three seeds. Numerical contrasts use unrounded values.

The paired bootstrap samples nonempty blocks of UTC origin dates with replacement. Each draw keeps all forecasts for a selected origin together. The random seed equals 20261219 + 100 times the lead in hours + the block length in days. Each block length uses 5,000 draws, no model refits and percentile endpoints of 2.5% and 97.5%. Negative differences favor trees over persistence or the lagged MLP over its current-only counterpart.

The 5 km analysis describes errors on station cases. Cases defined by future observations cannot be identified at issuance. Even the initial-visibility comparison is exploratory because it was developed after inspecting test results. The 1 km event belongs to the recurrent task. Its constant probability is the corresponding training event fraction. Wave direction refers to wind waves, and the wave record is a reanalysis product.

The pinned GitHub repository contains the training code. This source bundle includes the saved outputs and scripts for the paper diagnostics. All data sources retain their own terms of use. Raw data are excluded. The secondary Antwerp result was read from the archived evaluation. It was not independently regenerated.

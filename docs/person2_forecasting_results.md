# Person 2: Initial Visibility and Wave Forecasts

## What was implemented

- LSTM and GRU sequence models for observed station visibility and a
  below-1,000 m low-visibility proxy at 1-, 3-, and 6-hour horizons.
- LSTM and GRU multi-output forecasts for WAVERYS significant wave height,
  mean period (Tm02), and wind-wave direction at 3 and 6 hours.
- Chronological evaluation, train-only feature imputation/scaling, threshold
  selection on validation data, and persistence comparisons.
- The visibility models use 24 hours of history; wave models use 12
  three-hour observations (36 hours).

Run the training script with:

```powershell
python src\train_forecasters.py
```

Metrics are saved in `results/person2_forecasts.json`. Checkpoints are written
under `models/person2/` and are excluded from Git by `.gitignore`.

## Held-out test results

### Visibility and low visibility

The test set contains only 11, 10, and 8 below-1,000 m events at the 1-, 3-,
and 6-hour target horizons, respectively. Event metrics are therefore
high-variance and should be treated as preliminary.

| Horizon | Model | Visibility MAE (m) | Persistence MAE (m) | Low-vis F1 | Persistence F1 |
|---|---|---:|---:|---:|---:|
| 1 h | GRU | 410 | 198 | 0.583 | 0.727 |
| 3 h | GRU | 714 | 373 | 0.320 | 0.381 |
| 6 h | GRU | 820 | 526 | 0.167 | 0.105 |

At this initial training setting, the RNN visibility MAE does not beat
persistence at any horizon. The 6-hour GRU improves the low-visibility F1
relative to persistence, but only eight positive test cases are available.
This is not evidence of a stable improvement.

### Wave forecasts

| Horizon | Model | Hs MAE (m) | Persistence Hs MAE (m) | Tm02 MAE (s) | Persistence Tm02 MAE (s) | Direction circular MAE | Persistence direction MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| 3 h | LSTM | 0.059 | 0.049 | 0.234 | 0.203 | 18.19 deg | 15.52 deg |
| 3 h | GRU | 0.070 | 0.049 | 0.254 | 0.203 | 16.84 deg | 15.52 deg |
| 6 h | LSTM | 0.094 | 0.087 | 0.339 | 0.345 | 26.27 deg | 25.72 deg |
| 6 h | GRU | 0.104 | 0.087 | 0.348 | 0.345 | 25.40 deg | 25.72 deg |

The persistence baseline is stronger on most wave targets in this initial
experiment. The 6-hour LSTM period error and 6-hour GRU direction error are
slightly lower than persistence, but those gains are small. Model tuning,
seasonal/condition-based analysis, and independent buoy validation are needed.

## Caveats

- The low-visibility threshold is a proxy, not a confirmed meteorological fog
  label; present-weather codes have not yet been validated.
- The visibility experiment is station-level at Alexandria. It does not
  represent route-wide or onboard tanker visibility.
- The wave series is offshore gridded reanalysis at one selected cell, not a
  local buoy record.
- No model result here is a navigation or safety recommendation.

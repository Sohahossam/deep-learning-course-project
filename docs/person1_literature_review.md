# Person 1: Literature Review, Research Gap, and Questions

## Scope and evidence status

This is a focused, source-grounded review for the current Alexandria visibility
forecasting work package. It is not a systematic review of all maritime fog
forecasting research. The experiment uses one coastal airport station and
gridded atmospheric reanalysis; it does not observe visibility along a tanker
route or onboard a vessel.

## Literature synthesis

Fog and reduced visibility are local phenomena influenced by interacting
thermodynamic, moisture, turbulence, aerosol, and boundary-layer processes.
The review by Gultepe et al. discusses the difficulty of observing and
forecasting fog and the importance of combining measurements with suitable
physical representations. This supports treating station observations as the
target and reanalysis as contextual predictors, rather than treating a
reanalysis field as observed visibility [1].

NOAA's Integrated Surface Database (ISD) compiles hourly and synoptic surface
observations from multiple source systems. It includes visibility, present
weather, wind, temperature, dew point, pressure, and other variables, with
quality-control processing. This is suitable for a historical, station-level
visibility experiment, but the provider's documentation and field-level quality
codes must be respected. Multiple report types and irregular reporting times
also mean that raw rows cannot be treated as a uniformly sampled hourly series
without explicit aggregation and gap checks [2].

ERA5 is a global, hourly reanalysis that combines observations and a forecast
model through data assimilation. It includes atmospheric and ocean-wave
variables, but it is a gridded retrospective estimate, not a local visibility
observation and not necessarily an as-issued forecast available to an
operational system at prediction time. Its spatial resolution is also much
coarser than port-scale phenomena. Therefore, ERA5 is used here as historical
context; claims about operational forecasting or route-wide visibility require
separate validation and appropriately timed inputs [3].

## Research gap

For the resources currently available, the practical research gap is not that
visibility forecasting is wholly unstudied. It is the lack of a validated,
locally grounded comparison for the selected Alexandria station that:

1. forecasts observed station visibility at short horizons using strictly
   chronological evaluation;
2. quantifies whether ERA5 atmospheric features add value over an observation-
   only persistence/statistical baseline; and
3. reports missingness, coverage, low-visibility event performance, and
   uncertainty/limitations without presenting airport visibility as
   route-wide maritime visibility.

This is a dataset- and project-scoped gap inferred from the source coverage and
the proposed experiment. It should be checked against a broader literature
search before being presented as a claim about all prior research.

## Research objective

Build and evaluate a reproducible short-horizon visibility forecasting
baseline for NOAA ISD station 62318099999 (Alexandria International), using
observed station history and an ablation with temporally aligned ERA5
atmospheric features. Keep the output explicitly station-level.

## Research questions

- **RQ1:** How accurately can 1-, 3-, and 6-hour-ahead station visibility be
  forecast using persistence and a regularized regression baseline?
- **RQ2:** Does adding aligned ERA5 atmospheric context improve held-out
  visibility error relative to station observations alone?
- **RQ3:** For observations below the 1,000 m threshold, how do event
  precision, recall, F1, and probability calibration vary by forecast horizon?
- **RQ4:** How do irregular observation coverage, missing values, and the
  station-versus-route scale mismatch limit the conclusions?

## Testable hypotheses

- **H1:** Visibility forecast error increases with the prediction horizon.
- **H2:** ERA5 features may improve regression error over persistence on some
  horizons; this is an empirical question, not an assumed outcome.
- **H3:** Rare-event class imbalance makes overall error insufficient; event
  metrics and calibration should be reported alongside regression metrics.

## Operational definitions and method

- **Target:** NOAA ISD visibility in metres at the station.
- **Low-visibility proxy:** Visibility below 1,000 m. Until present-weather
  codes are decoded and validated, this must not be described as a confirmed
  meteorological fog event; precipitation, dust, and other causes can also
  reduce visibility.
- **Predictors:** Past/current station observations and time-aligned ERA5
  temperature, dew point, dew-point depression, pressure, cloud fraction, and
  10 m wind features. Do not use future reanalysis values as predictors.
- **Horizons:** 1, 3, and 6 hours. A target is retained only when the future
  observation is exactly at the requested horizon and remains inside the same
  chronological split.
- **Splits:** Chronological 70/15/15 train/validation/test. Fit imputation,
  scaling, and any feature selection on training data only.
- **Baselines:** Persistence and Ridge regression for visibility; persistence
  and class-weighted logistic regression for the low-visibility proxy.
- **Metrics:** Visibility MAE/RMSE; low-visibility precision, recall, F1, and
  Brier score; report positive-event counts and valid sample counts for every
  horizon. Compare station-only and station-plus-ERA5 inputs.

## Data findings and limitations

The supplied NOAA files contain Alexandria station observations from 2001 and
2015–2024, while the supplied ERA5 atmospheric file covers 2015–2025. The
archive contains duplicate timestamps from different report types and
substantial temporal gaps; duplicates are aggregated and forecast targets are
not allowed to bridge missing hours or split boundaries.

The ERA5 wave CSV in the supplied archive has no valid values for its wave
variables, so it is excluded. It cannot support wave forecasting or wave-model
validation. No local buoy, tanker onboard visibility, synchronized ship
telemetry, or route-wide visibility measurements were supplied. The
station-based results therefore cannot establish performance at sea or safety
of navigation.

A valid WAVERYS NetCDF file was subsequently supplied. It covers 2015-01-01
through 2024-12-23 at 3-hour cadence for the grid point closest to Alexandria
at approximately 31.20 deg N, 30.00 deg E. It provides significant height,
mean period, and wind-wave direction with no missing values at that point.
This supports regional wave-context extraction, but it is offshore reanalysis,
not a local harbor measurement or an observed tanker motion dataset.
Antwerp AIS was subsequently supplied as training, sparse-test, and
complete-test trajectory CSV files. The dataset is now cleaned to UTM 31N
metric coordinates and benchmarked with linear interpolation of missing
subtrajectory positions. The sparse-complete split must not be treated as a
vessel-disjoint split: 355 vessel IDs overlap between the training and test
sets. A separate vessel-disjoint evaluation is therefore needed before broad
generalization claims.

An initial, untuned baseline was run on the held-out chronological test set.
Persistence had lower visibility MAE than Ridge at all three horizons. Adding
ERA5 to Ridge did not improve MAE or RMSE over the station-only Ridge model in
this run. There were only 18, 17, and 15 low-visibility proxy events in the
1-, 3-, and 6-hour test targets, respectively; the class-weighted logistic
baseline had poor precision. These are exploratory results, not evidence that
ERA5 is generally unhelpful: feature/QC review, validation-only calibration,
and broader data coverage are still needed.

## References

1. Gultepe, I., Tardif, R., Michaelides, S. C., et al. (2007). “Fog Research:
   A Review of Past Achievements and Future Perspectives.” *Pure and Applied
   Geophysics*, 164, 1121–1159.
   https://doi.org/10.1007/s00024-007-0211-x
2. NOAA National Centers for Environmental Information. “Integrated Surface
   Database (ISD) / Global Hourly.”
   https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
3. Copernicus Climate Change Service. “ERA5 hourly data on single levels from
   1940 to present.”
   https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels
4. Maritime Guardian AI Research Implementation Manual (provided project
   report, 4 Dec 2026), especially the NOAA ISD, ERA5, system integration, and
   experimental design sections. This is project documentation, not an
   independent scientific publication.

## Immediate follow-up before final paper claims

1. Decode and apply the ISD quality flags for visibility and weather codes;
   verify how duplicate FM-12/FM-15 reports should be resolved.
2. Tune thresholds or calibration on validation data, never on the test set.
   The initial station-only versus station-plus-ERA5 comparison is available
   in `results/visibility_baseline_metrics.json`.
3. Check seasonal coverage and, if confirmed fog rather than low visibility is
   required, validate labels against ISD present-weather codes and document
   exclusions.
4. Search the relevant port/coastal forecasting literature more broadly and
   check for local visibility, buoy, and marine forecast observations before
   generalizing beyond this station.

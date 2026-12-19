# Supplemental evidence for the presentation
The existing slide deck describes the comparable station-only benchmark. If
you include the broader release in the talk, insert a separate slide after
the main result, or use these points during Q&A. Do not put the MLP and RNN
errors into a head-to-head table: their eligible test cohorts differ.

**Sequence model results.** At 6 h, the persistence baseline reached 526 m
visibility MAE. The LSTM averaged 824 m and the GRU 861 m across three seeds.
Persistence had the lowest sequence visibility MAE at all three horizons.

**Waves.** On 4,360 shared test windows, persistence had the lowest height
MAE at each horizon. The 6 h GRU modestly improved period MAE (0.339 vs
0.345 s) and circular direction MAE (25.2 vs 25.7 degrees). No test of
statistical significance or transfer to buoy observations was run.

**Physics.** The stored tanker example was reproduced exactly; its fixed
assumptions and equations were not validated against a real vessel. Do not
quote a reduction in collisions, grounding or travel time.

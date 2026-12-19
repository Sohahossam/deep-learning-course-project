# Maritime Guardian AI: implementation handoff

Base: GitHub main, commit 302bead15de797237662c34ae40d82dd4f7a23bd.
This copy adds the visibility experiment without replacing the team's existing
EDA, ERA5 summary, notebooks, AIS results, physics results or saved baselines.

## What the new evidence says

- NOAA Alexandria International station 62318099999, annual files indexed
  2015–2024. Evaluation origins with eligible target data end in August 2023;
  the last timestamps in the raw files do not establish test coverage.
- All methods score the same eligible held-out rows within each horizon. There
  are 9,375 / 8,324 / 6,916 rows at 1 / 3 / 6 hours; only 18 / 17 / 15
  have observed target visibility below 1 km. The sub-5-km regression subset
  contains 141 / 131 / 126 examples, not verified fog events.
- Persistence had lowest aggregate MAE; boosted trees had lowest RMSE at all
  three horizons. At 6 h, their MAEs were 492 m and 510 m, respectively;
  the lagged deep MLP reached 522 ± 8 m (mean ± sample SD across 3 seeds).
- At 6 h in the below-5-km diagnostic subset the current-only MLP was about
  6,299 m MAE, the lagged MLP 5,615 m, and boosted trees 5,571 m.
  Adding lags did not consistently improve overall MAE. Do not make a
  superiority claim based on these results.

## Rubric status

| Requirement | What is available | What remains |
|---|---|---|
| Research question and method | Narrowed station-history question, fixed chronological split, documented models | Don't claim a novel architecture |
| Experimental rigor | 3 seeds for both MLPs, validation model selection, same eligible test rows, history ablation and low-visibility diagnosis | No cross-station test or independently verified ERA5 ablation; no calibrated uncertainty |
| Reproducibility | Pinned experiment dependencies, download/analysis commands, saved results, audit tests and chart | NOAA may revise upstream files; compare the stored checksums |
| Paper | Editable LaTeX, generated table, figure, limitations and AI-use statement | Move into course template and verify roster, contributions and final checklist |
| Presentation | Results figure and notes below | Insert measured results into team slides; rehearse the 12-minute talk and five-minute Q&A |
| Final submission | ZIP assembled from the original repo plus this patch | Submit PDF, LaTeX, code and each member's confidential peer evaluation; verify course deadline and 3–4 person roster |
| Maritime integration | Existing modules remain in the repo | No end-to-end navigation or safety validation in this study |

## Slide copy and speaker notes

**Problem.** Can past station readings help forecast visibility one, three and
six hours ahead? The prediction target is visibility in metres, not fog.

**Protocol.** Chronological 70/15/15 split; exact-horizon labels do not cross
split boundaries. Compare persistence, Ridge, boosted trees and a three-hidden-
layer MLP on the same rows. Train the MLP with seeds 17, 42 and 73.

**Results.** Insert `results/noaa_study/visibility_mae.png`. Say: “Persistence
had the lowest average absolute error overall. Boosted trees had the lowest
RMSE, which penalizes large errors more heavily. Adding lags helped the MLP
on the lower-visibility subset, but did not give it the best aggregate score.”

**Limitations.** Single land station; sparse low-visibility events; incomplete
coverage; no operational decision or ERA5-fusion validation. The station-only
benchmark is the measured contribution, not validation of the whole system.

## Apply to GitHub

Nothing was pushed. Use the included patch on a fresh branch from the base
commit, or copy the added files/archive contents into your checkout. From the
root of the checkout, check for local work before applying:

```sh
git status
git switch -c visibility-study
git apply --check /path/to/Maritime_Guardian_Changes.patch
git apply /path/to/Maritime_Guardian_Changes.patch
```

Run the README commands and review the diff before committing. If your branch
has advanced and the patch no longer applies, merge only the named additions.

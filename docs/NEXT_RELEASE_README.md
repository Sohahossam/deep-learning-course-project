# Maritime Guardian AI — supplementary development release

## What is new
- `src/decision_support/calibration.py`: a generic split-conformal absolute-residual interval utility, with empirical coverage/width diagnostics. **No calibration on actual forecast residuals has been run here.** Exchangeability is a questionable assumption for temporally correlated weather observations. A rolling-origin calibration and independent test period are needed.
- `src/decision_support/route_screen.py`: deterministic screening of *supplied candidate summaries* by simplified UKC and collision-risk thresholds. This is **not** route generation, COLREGs compliance, physics-based maneuvering, or an operational optimizer. The scores are illustrative.
- `tests/test_decision_support.py`: six new unit tests for these helpers.
- `experiments/demo_decision_support.py`: synthetic-only demonstration. No maritime effectiveness results are claimed.
- `docs/FINAL_HANDOFF.md`: remaining university and research tasks with concrete acceptance criteria.

## Run from repository root
```powershell
py -m pip install -r requirements.txt
py -m unittest discover -s tests -v
py -m experiments.demo_decision_support
```

## Integration
The original ZIP is an archival release, **not a Git checkout**. These files are a supplementary development release. To put new work on GitHub, create a branch from the existing `main`, copy the new files listed above, rerun tests, review and open a PR. Do not overwrite `main` with the archive, and do not move the previously published `maritime-final-submission` tag. Use a new tag if the instructor approves a later version.

## Limitations
This addition does not train a perception network, establish calibrated forecasting uncertainty, validate a vessel simulator, or demonstrate reduced collision/grounding risk. Those require new data, integration, experiments and engineering review.

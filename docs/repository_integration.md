# Repository integration and evidence
Base main: `302bead15de797237662c34ae40d82dd4f7a23bd`.
Forecasting source: `841dfd57fc5d154d3f37040f52292c4f704e6c85`.
The other branches were read, not merged wholesale. Main already has the
physics prototype; preserve it. The Person 2 branch brings its own LFS data
history. The patch carries only source, documentation and derived metrics,
and includes a helper to fetch the two existing prepared inputs.

| Module | Evidence |
|---|---|
| Station-only visibility | Reproduced 3-seed MLP and its history ablation; persistence, Ridge and boosted-tree baselines |
| Sequential visibility and waves | Fixed seed handling, retrieved two pinned datasets, reran LSTM/GRU with three seeds; see sequence metrics |
| Tanker physics | Existing isolated prototype reproduced exactly; remains uncalibrated |
| Antwerp AIS | Existing linear gap-interpolation output is archived separately; not rerun as a causal tracker |
| Perception, calibrated uncertainty, optimization | Proposed scope; no trained perception, calibrated forecast or coupled policy evaluation in this release |

## Apply and push (Windows PowerShell or Bash)
Unzip the release, then copy `Maritime_Guardian_Release.patch` to a location
outside the clone so it does not get committed by accident. From the GitHub
checkout, make sure `git status` is clean:

```text
git fetch origin
git switch -c maritime-research-completion origin/main
git apply --check PATH_TO_Maritime_Guardian_Release.patch
git apply --index PATH_TO_Maritime_Guardian_Release.patch
git diff --cached --stat
git commit -m "Integrate and reproduce Maritime Guardian forecasts and paper"
git push -u origin maritime-research-completion
```

If the patch check fails because main changed, do not force it; apply on the
documented base and review the diffs before porting them. Open a pull request
against main. Once the team agrees on the actual course-submission commit,
create and push its course tag; don't submit the old main link as evidence
of the added experiments. The prepared CI has not yet run on GitHub.

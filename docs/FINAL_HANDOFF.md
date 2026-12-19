# Final handoff: evidence, blockers, and acceptance criteria

## Completed and preserved
- Three-seed station visibility and independent recurrent experiments and their recorded result tables.
- Standalone illustrative physics notebook, source, and documented caveats.
- Editable paper LaTeX, named/anonymous PDFs, Beamer source and presentation PDF.
- Dataset provenance documentation and archived data/checkpoints in this private ZIP.
- GitHub PR #3 merged and original `maritime-final-submission` tag published, per user's screenshots. This archive is not a live GitHub audit.
- Existing 11 automated tests passed on user's Windows machine, per screenshots.
- Additional unit-tested *synthetic-only* interval and candidate-screen helpers in this release.

## Submission blockers: require user/instructor input
1. **Official template**: retrieve `report_template.zip` from course portal. The included Overleaf ZIP is reconstructed and must not be represented as official. Reformat the paper and recompile.
2. **Team size**: the guide says 3–4 members; this project lists five. Obtain written instructor approval.
3. **Author verification**: confirm full names, affiliations, and actual contributions; the existing section describes proposed roles, not verified completed work.
4. **Confidential peer reviews**: each person fills the official LMS form privately; cannot be generated truthfully on their behalf.
5. **Submission**: verify deadline and LMS instructions, submit named PDF, source, repository tag and evaluations. Neither GitHub merge nor ZIP creation is LMS submission.
6. **Paper audit**: verify table values and figures against raw logs, check page limit, ensure LLM disclosure accurately covers assistance, and manually check bibliographic entries.
7. **Reproducibility**: run all required training commands in a clean environment and record run metadata; unit tests are not equivalent to full training replication.

## Research expansion (not claimed completed)
- Train a perception model on licensed, documented maritime imagery with train/test separation and detection/segmentation metrics.
- Evaluate forecasting uncertainty on chronological calibration and untouched test windows; report conditional coverage by season and low-visibility subgroup.
- Calibrate vessel parameters, bathymetric datum and hydrodynamic forces; independently validate against observations.
- Couple forecasts, vessel motion, obstacles and route planning with COLREGs-aware constraints; compare to a fixed baseline across paired scenarios and multiple seeds.
- Report safety-margin violations, collisions, grounding, feasibility, runtime and failure cases; no improvement claims until measured.

## Existing study integrity
The published paper correctly states that persistence beats some neural forecasts. Do not insert synthetic route-screen demo outputs into its measured Results section. The paper's focus should remain the supported forecasting experiments unless the integrated system is independently evaluated.

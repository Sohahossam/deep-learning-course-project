# Maritime Guardian AI — submission checklist
This is a working package based on the visible course PDF. It is not the university's original template ZIP and nothing is submitted or pushed.

## Included
- Named paper PDF and editable LaTeX; anonymous preview PDF is separate if an optional venue requires it.
- Twelve-slide Beamer presentation, its source, a timed speaker script and likely Q&A.
- Updated code snapshot with the benchmark, saved results, plot, requirements and tests; a tested Git patch is included in the code archive.
- Paper source includes result inputs and figure assets. The role breakdown is the one supplied by the team and is pending final sign-off.

## What the team must do
1. Download the original `report_template.zip` from the course page if available and transfer the contents; otherwise ask the TA whether the layout reconstructed from the supplied PDF is acceptable. Do not rename this ZIP to imply it came from the university.
2. Confirm the five-person exception (the Student Guide states 3–4); confirm full names, official affiliations if required, and each person's actual roles. No professor was listed as an author without evidence.
3. Each member submits their own confidential teammate evaluation in the LMS. Do not combine evaluations into the shared paper or repo. No scores or reviewer opinions were filled out for anyone.
4. Apply the included patch on a branch, run the README commands, then push and tag the actual tested commit for the course. Do not use the older public main commit as evidence for the new run.
5. Upload the named paper PDF, LaTeX source and tagged repo URL, and verify the actual LMS deadline. Rehearse the 12-minute presentation and prepare for five minutes of questions.
6. Optional: only use the anonymous preview to plan a venue submission. Check the venue's own author, anonymity and AI-tool rules; the shared source package contains named materials, and must not be uploaded as anonymous supplementary material.

## Packaging map
- `paper/main.pdf`: named paper to review.
- `paper/anonymous.pdf`: optional anonymous PDF to review separately.
- `Maritime_Guardian_Overleaf_Source.zip`: upload this **inner** ZIP via Overleaf → New Project → Upload Project. Select `main.tex` as the main document.
- `presentation/talk.pdf`: use full-screen for the talk. `talk.tex` is editable and `Speaker_Notes.md` has the rehearsal timing.
- `Maritime_Guardian_Changes.patch`: apply to the checked base commit; it contains source changes, not a GitHub push or a course submission.
- `PEER_EVALUATION_PREP.md`: private prep only; submit using the LMS form.

## Release update
Use the new release patch and `docs/repository_integration.md`; it supersedes
the earlier changes patch. The paper now includes the three-seed recurrent
experiment, the existing physics prototype reproduction, and a clearly
labelled integration plan. The accompanying 12-minute presentation remains
the focused talk for the primary station-only benchmark; see the supplemental
presentation/SEQUENCE_RESULTS_BRIEF.md for the new figures.

## Notebook and data addendum
The release now includes the newer Person 3 notebook and a model-by-model
data provenance guide (`docs/model_datasets.md`). The neural forecast
benchmarks and the Antwerp engineering case study are separate. The code
archive does not include raw AIS data or the unverified Antwerp ERA5 wind
extract. Do not report the saved wind-load estimates as a validation.

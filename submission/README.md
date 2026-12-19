# Maritime Guardian AI

Deep Learning for Coastal Visibility and Wave Forecasting · Alamein International University

The runnable submission covers the Alexandria station comparison, recurrent visibility and wave experiments, paired error analysis and a separate tanker sensitivity study. Original experiment source [227e1b0](https://github.com/Sohahossam/deep-learning-course-project/tree/227e1b091d77deadba57a691b35c0219ceac834a). This package supersedes the historical draft and exploratory notebooks. The forecasts were evaluated separately from the vessel calculations. Never use the example for navigation.

## Quick verification

From this folder, run the following in Bash on Linux with Python 3.12. The first command uses only the standard library. The reference training environment used the CPU build of PyTorch.

    python3 verify.py
    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python paper/analysis/build_evidence.py
    python paper/sensitivity.py .
    python src/plot_visibility_study.py --results paper/analysis/records

These checks need no observations after installation. The 17 tests include six engineering checks. The 144-row grid verifies agreement with the code, without validating real vessel behaviour. See paper/README.md to compile the manuscript.

| Output | Source or command |
| --- | --- |
| Tables 1–5 and Figures 1–2 | paper/analysis/build_evidence.py reads analysis records and derived diagnostics |
| Table 6 | paper/sensitivity.py with argument . writes paper/sensitivity.csv and paper/tables/sensitivity.tex |
| Station plot on slide 8 | src/plot_visibility_study.py reads table.csv |
| Tree robustness | src/check_tree_seeds.py data/raw/noaa_study writes paper/analysis/records/tree_seeds.json |
| Recurrent estimates | paper/analysis/records/sequence contains scores for seeds 17, 42 and 73. The 24 weights are in models/ |
| Physics reference | python src/physics/run_physics.py writes results/physics_model_results.json |
| Archived AIS interpolation | paper/analysis/records/reconstruction_metrics.json. Source files are required to repeat this separate exercise with python src/prepare_ais.py --downloads data/raw |

## Repeat training

Install Git and Git LFS. Allow access to NOAA and the team's GitHub LFS objects. Run in a fresh extraction with the environment above active.

    bash rerun.sh

This downloads the ten annual Global Hourly station files into data/raw/noaa_study and fetches the two processed sequence inputs from pinned revision 841dfd5. Public inputs may change or become unavailable. Raw observations are excluded. To use a local cache, place 2015.csv through 2024.csv in the station directory and visibility_hourly.csv and waverys_hourly.csv in data/sequence-inputs. The annual inputs and both sequence files have hashes in paper/analysis/records/verification.json.

New station, sequence, model and physics outputs go under rerun/. The script also refreshes derived diagnostics, the tree check and the sensitivity grid. It compares new results and weights byte for byte with the reference before rebuilding exhibits from the verified records. CPU, software or file differences can cause a mismatch. Inspect the reported file before interpreting new results. The archived AIS figure is excluded from this comparison.

See paper/analysis/README.md for the statistical procedure, paper/sections/endmatter.tex for dataset terms, and paper/sections/declarations.tex for authorship and assistance. The original repository provides no general code licence.

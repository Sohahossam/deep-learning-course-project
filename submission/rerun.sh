#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p rerun/sequence
python verify.py
python -m unittest discover -s tests -v
python src/run_visibility_study.py --download --output rerun
python src/fetch_sequence_inputs.py
for seed in 17 42 73; do
    python src/train_forecasters.py --visibility data/sequence-inputs/visibility_hourly.csv \
        --waves data/sequence-inputs/waverys_hourly.csv --epochs 8 --threads 2 --seed "$seed" \
        --output "rerun/sequence/seed_$seed.json" --model-dir "rerun/models/$seed"
done
(cd rerun && python ../src/physics/run_physics.py)
cp rerun/results/physics_model_results.json rerun/physics_model_results.json
python paper/analysis/check_inputs.py . data/raw/noaa_study data/sequence-inputs
python paper/analysis/replay_station.py . data/raw/noaa_study
python src/check_tree_seeds.py data/raw/noaa_study
python paper/sensitivity.py .
python verify.py --rerun
python paper/analysis/build_evidence.py
python src/plot_visibility_study.py --results rerun

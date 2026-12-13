#!/usr/bin/env bash
# Controlled experiments of Section 5.1 (Figure 2): the same signal in other time units and origins, 24 tones against
# the Cramer-Rao bound, frequency trajectories, and the ablation. CPU only; the four commands can run in parallel.
# Writes results/controlled/{invariance,efficiency,trajectories,ablation}.json.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
mkdir -p results/controlled
for exp in invariance efficiency trajectories ablation; do
  OMP_NUM_THREADS=2 $PYTHON experiments/mechanism.py "$exp" --out "results/controlled/$exp.json"
done

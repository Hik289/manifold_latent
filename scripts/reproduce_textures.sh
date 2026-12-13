#!/usr/bin/env bash
# Periodic textures (Table 2): every optimizer selects one configuration on three tuning textures, then one final run
# per test texture and optimizer. 318 CPU runs; JOBS of them in parallel. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
TEST=1.1.10,1.1.12,1.2.04,1.2.10,1.2.12,1.3.05,1.3.10,1.4.01,1.4.04,1.4.08,1.4.09,1.5.01,1.5.02,1.5.06,1.1.05
TUNE=1.1.04,1.3.12,1.4.06
OMP_NUM_THREADS=1 $PYTHON experiments/sweep.py --exp texture --data "$TEST" --tune_data "$TUNE" \
  --lrs 3e-3,1e-2,3e-2 --jobs "${JOBS:-4}" --root runs/tex --axis2 harp:exit_alpha:1e-3,1e-2,5e-2 --python "$PYTHON"

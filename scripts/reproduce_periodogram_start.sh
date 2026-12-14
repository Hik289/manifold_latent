#!/usr/bin/env bash
# HARP+P: HARP started from the periodogram peaks that Adam+P starts from (the "periodogram start" comparison).
# Time series: 20 series x 9 configurations + 20 final runs; textures: 3 tuning textures x 9 + 15 final runs.
# 242 CPU runs; JOBS of them in parallel. Resumable: runs whose record exists are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
SERIES=AirPassengers,co2,nottem,sunspots,lynx,UKgas,USAccDeaths,ldeaths,UKDriverDeaths,taylor,gas,wineind,a10,h02,usmelec,ausbeer,elecequip,qauselec,JohnsonJohnson,sunspot.year
TEST=1.1.10,1.1.12,1.2.04,1.2.10,1.2.12,1.3.05,1.3.10,1.4.01,1.4.04,1.4.08,1.4.09,1.5.01,1.5.02,1.5.06,1.1.05
TUNE=1.1.04,1.3.12,1.4.06
OMP_NUM_THREADS=1 $PYTHON experiments/sweep.py --exp timeseries --opts harp_fft --data "$SERIES" --jobs "${JOBS:-8}" \
  --root runs/ts_hp --axis2 harp_fft:exit_alpha:1e-3,1e-2,5e-2 --python "$PYTHON"
OMP_NUM_THREADS=1 $PYTHON experiments/sweep.py --exp texture --opts harp_fft --data "$TEST" --tune_data "$TUNE" \
  --lrs 3e-3,1e-2,3e-2 --jobs "${JOBS:-4}" --root runs/tex_hp --axis2 harp_fft:exit_alpha:1e-3,1e-2,5e-2 --python "$PYTHON"

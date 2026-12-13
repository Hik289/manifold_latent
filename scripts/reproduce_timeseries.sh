#!/usr/bin/env bash
# Classic time series (Table 1): validation of 66 configurations per series, then one final run per optimizer.
# 1,480 CPU runs; JOBS of them in parallel. Resumable: runs whose record exists are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
SERIES=AirPassengers,co2,nottem,sunspots,lynx,UKgas,USAccDeaths,ldeaths,UKDriverDeaths,taylor,gas,wineind,a10,h02,usmelec,ausbeer,elecequip,qauselec,JohnsonJohnson,sunspot.year
OMP_NUM_THREADS=1 $PYTHON experiments/sweep.py --exp timeseries --data "$SERIES" --jobs "${JOBS:-8}" \
  --root runs/ts --axis2 harp:exit_alpha:1e-3,1e-2,5e-2 --python "$PYTHON"

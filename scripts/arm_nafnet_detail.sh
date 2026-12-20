#!/usr/bin/env bash
# Start from the checkout. RuntimeMaxSec bounds every descendant, including panel jobs.
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
remaining=$(.venv/bin/python -c 'import time; from run_nafnet_detail import DEADLINE; print(int(DEADLINE.timestamp()-time.time()))')
if (( remaining < 120 )); then
    echo "Workstation window closed" >&2
    exit 1
fi
for stage in detail directional student; do
    scripts/freeze_nafnet_detail.sh "$stage"
done
systemd-run --user --unit=demosaic-dec26 --collect --working-directory="$PWD" \
    --property="RuntimeMaxSec=${remaining}s" --property=TimeoutStopSec=120s \
    --setenv=OMP_NUM_THREADS=3 --setenv=OPENBLAS_NUM_THREADS=1 \
    /bin/bash -c 'source scripts/env.sh && export PYTHONPATH=src:scripts && exec .venv/bin/python -u scripts/run_nafnet_detail.py >>.cache/unified-v11/dec26/queue.log 2>&1'

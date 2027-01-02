#!/usr/bin/env bash
# Preserve the existing training snapshots and hand over at the queue lock.
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
work=.cache/unified-v11/dec26
mkdir -p "$work"
options=()
args=()
program=scripts/run_nafnet_detail.py
case "${1:-}" in
    pause) touch "$work/selective.pause"; exit 0 ;;
    resume) rm -f "$work/selective.pause"; exit 0 ;;
    --followups|--pilots|--reconstruction|--sensor|--learned|--priority|--refinement|--recovery)
        unit=demosaic-selective
        log=selective-queue.log
        args=(--followups)
        options=(--property=Nice=10 --property=CPUWeight=25 --property=IOWeight=25
                 --property=IOSchedulingClass=best-effort --property=IOSchedulingPriority=7)
        names=$(.venv/bin/python -c 'import json; print(" ".join(json.load(open("configs/nafnet-detail.json"))["followups"]))')
        read -ra stages <<< "student $names"
        if [[ "$1" == --pilots ]]; then
            program=scripts/run_nafnet_pilots.py
            unit=demosaic-nafnet-pilots
            log=pilot-queue.log
            args=()
            names=$(.venv/bin/python -c 'import json; print(" ".join(json.load(open("configs/nafnet-detail.json"))["pilots"]))')
            read -ra stages <<< "$names"
        elif [[ "$1" == --recovery ]]; then
            program=scripts/run_nafnet_recovery.py
            unit=demosaic-nafnet-recovery
            log=recovery-queue.log
            args=()
            names=$(.venv/bin/python -c 'import json; print(" ".join(json.load(open("configs/nafnet-detail.json"))["recovery_trials"]))')
            read -ra stages <<< "$names"
        elif [[ "$1" == --refinement ]]; then
            program=scripts/run_nafnet_reconstruction.py
            unit=demosaic-nafnet-refinement
            log=refinement-queue.log
            args=(--refinement)
            names=$(.venv/bin/python -c 'from run_nafnet_reconstruction import stages, queue, read; print(" ".join(stages(read(queue.CONFIG), "refinement")))')
            read -ra stages <<< "$names"
        elif [[ "$1" == --priority ]]; then
            program=scripts/run_nafnet_reconstruction.py
            unit=demosaic-nafnet-priority
            log=priority-queue.log
            args=(--priority)
            names=$(.venv/bin/python -c 'from run_nafnet_reconstruction import stages, queue, read; print(" ".join(stages(read(queue.CONFIG), "priority")))')
            read -ra stages <<< "$names"
        elif [[ "$1" == --learned ]]; then
            program=scripts/run_nafnet_reconstruction.py
            unit=demosaic-nafnet-learned
            log=learned-queue.log
            args=(--learned)
            names=$(.venv/bin/python -c 'import json; print(" ".join(json.load(open("configs/nafnet-detail.json"))["learned_trials"]))')
            read -ra stages <<< "$names"
        elif [[ "$1" == --sensor ]]; then
            program=scripts/run_nafnet_reconstruction.py
            unit=demosaic-nafnet-sensor
            log=sensor-queue.log
            args=(--sensor)
            names=$(.venv/bin/python -c 'import json; print(" ".join(json.load(open("configs/nafnet-detail.json"))["sensor_trials"]))')
            read -ra stages <<< "$names"
        elif [[ "$1" == --reconstruction ]]; then
            program=scripts/run_nafnet_reconstruction.py
            unit=demosaic-nafnet-reconstruction
            log=reconstruction-queue.log
            args=()
            names=$(.venv/bin/python -c 'import json; print(" ".join(json.load(open("configs/nafnet-detail.json"))["reconstruction"]))')
            read -ra stages <<< "$names"
        fi
        ;;
    "")
        unit=demosaic-dec26
        log=queue.log
        stages=(detail directional student)
        ;;
    *) echo "Usage: $0 [--followups|--pilots|--reconstruction|--sensor|--learned|--priority|--refinement|--recovery|pause|resume]" >&2; exit 2 ;;
esac
for stage in "${stages[@]}"; do
    scripts/freeze_nafnet_detail.sh "$stage"
done
systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
    --property=TimeoutStopSec=180s "${options[@]}" \
    --setenv=OMP_NUM_THREADS=3 --setenv=OPENBLAS_NUM_THREADS=1 --setenv="QUEUE_LOG=$work/$log" \
    /bin/bash -c 'source scripts/env.sh && export PYTHONPATH=src:scripts && exec .venv/bin/python -u "$@" >>"$QUEUE_LOG" 2>&1' "$unit" "$program" "${args[@]}"

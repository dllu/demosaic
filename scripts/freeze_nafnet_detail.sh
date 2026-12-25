#!/usr/bin/env bash
# One immutable checkout per stage. Reusing a stage never silently changes its trainer.
set -euo pipefail
project=$(git rev-parse --show-toplevel)
cd "$project"
stage=${1:?stage}
[[ "$stage" =~ ^[a-z0-9-]+$ ]]
work="$project/.cache/unified-v11/dec26"
mkdir -p "$work"
exec 9>"$work/installation.lock"
flock 9
# Preserve the pre-recovery checkouts and their original links.
slot="$stage"
case "$stage" in
    detail|directional) ;;
    *) slot="$stage-native" ;;
esac
if [[ ! -L "$work/$slot-source" ]]; then
    revision=$(git rev-parse HEAD)
    checkout=$(mktemp -d "$work/$slot-$revision.XXXXXX")
    git archive "$revision" -- scripts src configs pyproject.toml \
        ':(exclude)src/demosaic/weights' \
        ':(glob)docs/results/v11-backbone-gate0/nafnet-training-kernels*.json' \
        docs/results/unified-native-sensor-v10/training-tail-calibration.json | tar -xf - -C "$checkout"
    ln -s "$project/.cache" "$checkout/.cache"
    echo "$revision" > "$checkout/REVISION"
    ln -s "$(basename "$checkout")" "$work/$slot-source"
fi
run=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["run_name"])' \
    "$work/$slot-source/configs/nafnet-detail.json" "$stage")
external="/mnt/external/demosaic/workspace-cache/runs/$run"
mkdir -p "$external"
if [[ ! -L ".cache/unified-v11/$run" ]]; then
    ln -sT "$external" ".cache/unified-v11/$run"
fi
test "$(realpath ".cache/unified-v11/$run")" = "$external"

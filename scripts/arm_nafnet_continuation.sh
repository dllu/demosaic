#!/usr/bin/env bash
# Install the two local services for the authorized workstation and existing conversation.
set -euo pipefail
project=$(git rev-parse --show-toplevel)
cd "$project"
work="$project/.cache/unified-v11/continuation"
mkdir -p "$work"
exec 9>"$work/installation.lock"
flock 9
if [[ ! -L "$work/source" ]]; then
    revision=$(git rev-parse HEAD)
    checkout=$(mktemp -d "$work/source-$revision.XXXXXX")
    git archive "$revision" -- scripts src configs pyproject.toml \
        ':(exclude)src/demosaic/weights' \
        ':(glob)docs/results/v11-backbone-gate0/nafnet-training-kernels*.json' \
        docs/results/unified-native-sensor-v10/training-tail-calibration.json | tar -xf - -C "$checkout"
    ln -s "$project/.cache" "$checkout/.cache"
    echo "$revision" > "$checkout/REVISION"
    ln -s "$(basename "$checkout")" "$work/source"
fi
test -f "$work/source/scripts/train_nafnet_continuation.py"
cmp configs/nafnet-continuation.json "$work/source/configs/nafnet-continuation.json"
.venv/bin/python - "$work/review-thread.json" <<'PY'
import datetime
import json
import os
import sys
import time
import uuid
from pathlib import Path

binding = Path(sys.argv[1])
if not binding.exists():
    thread = str(uuid.UUID(os.environ["CODEX_THREAD_ID"]))
    temp = binding.with_suffix(".tmp")
    temp.write_text(json.dumps({
        "thread": thread, "armed_unix": time.time(),
        "armed_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }, indent=2) + "\n")
    temp.replace(binding)
PY
systemctl --user enable --now "$project/configs/systemd/demosaic-nafnet-continuation.service" \
    "$project/configs/systemd/demosaic-nafnet-reviews.service"

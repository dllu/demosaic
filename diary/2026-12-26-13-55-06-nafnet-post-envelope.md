# Queue controlled NAFNet pilots after Envelope

Recorded: 2026-12-26T13:55:06-08:00 (America/Los_Angeles).

The [Locality 102 MP measurements](../docs/results/native-nafnet-locality-012000/report.md#102-mp-export) are complete. The 384/32 means were 41.84 and 50.74 s amid competing GPU work. Quality ran at 48.15 and 48.92 s in those trials. The [photo history](../docs/performance-history.md), [platform](../docs/gfx-qualitative.md) and [cab](../docs/gfx-green-mesh.md) already include Locality. No newly trained endpoint or change in recommendation.

Envelope entered training at 13:39 Pacific on its original revision. The [post-Envelope experiments](../docs/results/nafnet-pilots/report.md) test the proposed teacher fade, stronger repeat and fine structure supervision and metadata conditioning. They keep the raw release and all held-out observations separate. A long run waits on the matched results and actual image inspection. The supervisor requires the original queue to complete before starting diagnostics or training. Each of Fade, Balance and FiLM starts from the same Directional EMA.

The [raw input audit](../docs/results/nafnet-pilots/read-inputs.json) suggests checking concentrated corrections on 7D-1 separately from the average pedestal. The [Colab gradient check](../docs/results/nafnet-pilots/t4-recompute.jsonl) passed both patch sizes on a T4 with activation checkpointing. Only code and the experiment config left the machine. The server reported no remaining assignment and 199.95 CU. CPU tests passed with 220 tests and 25 local CUDA skips. The GB10 still needs to run the queued gradient, optical, tail, seam and timing checks.

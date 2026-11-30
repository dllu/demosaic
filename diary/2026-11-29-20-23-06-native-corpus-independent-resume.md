# Resume native training independently of inference benchmarks

Recorded: 2026-11-29T20:23:06-08:00 (America/Los_Angeles).

The second trainer received SIGTERM while suspended for profiling. Its durable EMA, optimizer and RNG state at update 13,000 supplied the next worker. Across the 250 replayed logged updates, 32 source audits and ten learning rates matched. The maximum absolute logged loss change was 0.000634 in BF16 training. The current worker runs in an independent session. Timings that overlap its GPU work are recorded separately. [Training report and both resumes](../docs/native-corpus-100k.md#training)

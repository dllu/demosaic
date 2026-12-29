# Matched reconstruction trials and optical graph replay

Recorded: 2026-12-28T21:08:04-08:00 (America/Los_Angeles).


[Generalbase and Innovation](../docs/results/nafnet-innovation/report.md) are queued after Combined using immutable trainers at `1fa2a189`. Each gets 12k updates. The ordinary photo allocation recovers from 1,154 to 3,944. Both start with the same optical prediction. The new head uses learned filters of the measured Bayer discrepancy. Quality and timing remain open.

On FiLM, full optical CUDA Graph replay passed synthetic and real two-tile checks. Inductor changed the reference beyond the test tolerance and stays disabled. The simulated deep FP8 path costs 0.0042 dB on the small ordinary photo panel. There is no native FP8 speed result. The queue will time the graph on both cached 102 MP scenes when it owns the lock. No existing job or default changed. [Recovery](../docs/nafnet-detail.md#operation)

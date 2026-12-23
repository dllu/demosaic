# Queue matched 26-block NAFNet students

Recorded: 2026-12-22T16:34:21-08:00 (America/Los_Angeles).


The [initialization comparison](../docs/results/nafnet-student-preview/selective-init.jsonl) kept all decoder blocks and removed ten blocks only at the last encoder and bottleneck of the [Directional EMA](../docs/results/native-nafnet-directional-024000/report.md). That left 37.251 dB of the intact teacher's 37.688 dB across 80 development observations before fine-tuning. The subset informed the choice of architecture. Keep the 427-photo and measured-camera panels separate.

Armed [four matched 12k experiments](../docs/nafnet-detail.md#selective-students) at source `3ab3d00dc8444916498790244ce5d806f41f4412`. Each starts from Directional SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`. Compare each change with the preceding recipe using the same seed and 288,000 examples. The 32-pixel overlap experiment has its own engine receipt, paired exports and context diagnostic.

Verified the original 84k student held the training lock and the selective supervisor waited behind its queue. The live service rejected a runtime limit change. Its successor has unlimited runtime and can recover unfinished student work using the frozen original sources. [Operation and pause controls](../docs/nafnet-detail.md#operation) cover personal use and reboot recovery.

All four frozen trainers passed CPU checks with the real teacher and synthetic repeat, strand and optics batches. Gradients were finite and checkpoint reload reproduced predictions exactly. The targeted suite passed 96 tests with two skipped. No follow-up GPU training, full-panel scores, native inspections or 102 MP measurements were available at queue time. Keep Quality 2 as the local recommendation.

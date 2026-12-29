# Use the 102 MP depth timings to shorten the NAFNet queue

Recorded: 2026-12-29T14:21:32-08:00 (America/Los_Angeles).

The [two-scene depth screen](../docs/results/nafnet-depth/report.md#full-frame-depth-timings) put the 28-block subset at 28.93 and 28.80 s on the GB10. The full teacher missed 30 s on the cab and exceeded 30 s including CLI startup on both files. The first 26-block cab result drifted alongside its Quality control. All nine engine and export receipts are preserved. None of the subsets has received training.

[Generalbase at 6k](../docs/results/nafnet-innovation/report.md#generalbase-at-6k) improved 13 of 16 ordinary photo means from 3k but still trailed Compact on every source. FiLM and Multiscale had lost ground between 6k and 12k on those same observations. Keep the learned pair, then isolate two extra encoder blocks and peak learning rate on the restored photo mix. Use General4 to check a much smaller trunk on the same mix.

The [revised queue](../docs/nafnet-detail.md#operation) replaces 144k unstarted updates with 36k. Preserve nine earlier recipes and their frozen sources for targeted comparisons. The [handoff record](../docs/results/nafnet-depth/capacity-handoff.json) binds the Generalbase optimizer at step 8,202. The supervisor now checks optical graph exports against matching local32 TIFFs for the trained variants. No new training endpoint or change to the recommended model.

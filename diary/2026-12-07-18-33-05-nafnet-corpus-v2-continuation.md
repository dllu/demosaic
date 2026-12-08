# Queue the 240k corpus-v2 continuation and retire pre-Quality predictions

Recorded: 2026-12-07T18:33:05-08:00 (America/Los_Angeles).

The GB10 continuation starts from the complete 80k warm NAFNet EMA after the corpus-v2 producer publishes its final release. Stage 1B adds 120k steps at 256 and 120k at 320. Its fresh AdamW peaks at 0.0001. Stage 2 trains a conditional optical readout for 24k steps on the frozen 1B trunk. The queue requests native inspection and endpoint bookkeeping in the owner's original Codex thread. Training times, PSNR and photographic comparisons for the new stages are pending. [Schedule and evaluation](../docs/nafnet-continuation.md) · [Configuration](../configs/nafnet-continuation.json)

The handoff compares the 80k DSCF3842 shadow specks against Quality on both native cab crops and both registered profiles. Excess specks enable a synthetic negative read-noise tail fitted to the paired training bank. The queue repeats the diagnostic at 1B 20k, 120k and 240k and after optical refinement. [Earlier RAW intervention](../docs/comparisons/unified-frame/native-bakeoff-triage.md#ochanomizu-specks-and-mesh-crossings)

Permanently retiring pre-Quality model predictions and redundant display exports freed 471,748,947,968 allocated bytes. The original manifest digest, all 95,336 cache paths, both camera banks, canonical input paths and the protected qualitative sources passed verification. The per-file ledger records each retired physical path and its symlink aliases. [Storage and retirement receipt](../docs/storage.md#december-7-continuation-headroom)

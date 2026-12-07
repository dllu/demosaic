# Concentrate native training on warm NAFNet and test cab specks

Recorded: 2026-12-07T08:37:08-08:00 (America/Los_Angeles).

Warm NAFNet at 2k scores 34.446 dB on 427 photos and leads warm NAF-X at 10k by 1.341 dB. We finished broad-panel and native reviews for the two short pilots and both comparison checkpoints. At the user's request the GB10 scheduler finished the active slice, paused the five other full runs, and resumed warm NAFNet with all optimizer time. Both X-Restormer checkpoints round-trip on CPU despite seven interrupted live saves. [Checkpoint review](../docs/comparisons/unified-frame/native-bakeoff-triage.md) · [PSNR history](../docs/performance-history.md)

Both warm models show isolated dark marks on the original cab. A diagnostic replacement of 41 unusually low raw samples removed 27 of 33 marks from the 6k NAFNet nominal cab crops. The original RAWs and training recipe were preserved. [Cab investigation and independent references](../docs/gfx-green-mesh.md) · [Platform, fence and native sky](../docs/gfx-qualitative.md) · [37-case fixed replay](../docs/results/native-bakeoff-triage/fixed/fixed.json)

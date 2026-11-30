# Complete the 100,000-update native Corpus retrain

Recorded: 2026-11-30T07:19:21-08:00 (America/Los_Angeles).

The nine-block native model completed 100,000 updates at batch 16. Training used 13 h 8 min 16 s across three workers. All 90,778 ordinary photo sources were visited five times. The final EMA is bound to the optimizer checkpoint and the frozen training source. [Training and source-order verification](../docs/native-corpus-100k.md#completed-100000-update-retrain)

The fixed 427-photo score reached 36.633 dB. Known/unseen measured-CFA means reached 54.126/53.920 dB. The final EMA beat the 50k progress checkpoint on 425 of 427 photo means. Full Corpus led it on all 427. Rebuilt the PSNR charts with all five native training checkpoints and verified the 13 chart tests. [Paired source means](../docs/results/native-corpus-100k/step100000/paired-photos.json) · [Version history](../docs/performance-history.md)

The 32 photographic windows in the 102 MP frame gained 2.612 dB over binned fast Corpus. Inspected two matched photographic triplets, the coarse chain link, foliage, sky and building, both cab ROIs at both priors with both JPEGs, and six Q2/Sony/GFX50R windows. Bracket openings and roof boundaries survive. The fine cab mesh remains largely absent without the optional Bayer fit. [Platform review](../docs/gfx-qualitative.md) · [Cab review](../docs/gfx-green-mesh.md) · [Additional cameras](../docs/cross-camera-qualitative.md)

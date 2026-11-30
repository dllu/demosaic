# Faster Bayer normalization on three 100 MP cameras

Recorded: 2026-11-29T19:26:59-08:00 (America/Los_Angeles).

The native run completed its first durable checkpoint after resume at update 8,000. Its 32-photo training monitor reached 35.637 dB. The last full 427-photo evaluation is the 5k EMA at 35.472 dB. [Training and comparisons](../docs/native-corpus-100k.md)

The H6D previously missed ten seconds in both fresh exports. Parallelizing RAW normalization cut its median full LibRaw read by 0.209 s. All 24 full-mosaic reads on three cameras preserved the FP32 pixels and metadata. Before the normalization change, 5,918 CPU tests passed with 48 skipped. All 60 targeted normalization, calibration and RGB16 streaming tests passed with the change. Fresh TIFF timings for this revision remain pending. [Deployment measurements](../docs/native-corpus-deployment.md#fresh-launch-decoding-and-clipped-exposures)

# Packed Bayer, FP8 and flow against Corpus on 102 MP RAWs

Recorded: 2026-11-29T16:14:30-08:00 (America/Los_Angeles).


Tested the November 29 [quality and speed review](../docs/project-review-quality-speed-2026-11-29.md). Trained a packed-Bayer restoration model, its FP8 QAT continuation, a wider DINO-guided multiscale arm, and a measurement-conditioned flow. All four reached their final updates. The EMA checkpoints, full fixed photo and measured-camera scores, native crops, 102 MP sheet tests and fresh TIFF exports are in the [implementation report](../docs/packed-unfolded-review.md) and [training archive](../docs/results/packed-unfolded-v1/training.json).

The strongest student reached 30.704 dB versus Corpus 100k's 37.247 dB. Its six 102 MP launches took 5.46–6.69 s. The FP8-trained parent and two-step flow lost weak-wire response and gained gap error when the flow was enabled. Keep Corpus recommended. CUDA screening reproduced all platform float samples and all cab TIFF samples. The user supplied seven 30-second GFX100S darks, ISO50–3200, one per setting. Against the matched 14-bit ISO100 public frame, the measured spatial floor and the fitted shot slope give a median 98.35% shot contribution. The [dark sweep](../docs/gfx100s-30s-dark-sweep.md) includes three manufacturers and the contrasting underexposed railway profiles. A temporal read-noise estimate needs repeated exposures at the same setting.

Updated the [PSNR history](../docs/performance-history.md), [platform review](../docs/gfx-qualitative.md), [green mesh review](../docs/gfx-green-mesh.md) and [three-camera review](../docs/cross-camera-qualitative.md). The general model configuration continues to select Corpus 100k.

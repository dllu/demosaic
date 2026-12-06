# Camera-source sampling and electronic-noise transfer

Recorded: 2026-12-05T20:03:21-08:00 (America/Los_Angeles).


Camera sampling advanced from 6k to 8k and reached 37.2438 dB on 427 photographs, within 0.004 dB of Quality. Its weak left cab direction fell to 26.5%. Photographic surfaces and signed-green interpolation gained 0.284 dB on supplied optics at the matched 6k budget. Normalizing regional teacher comparisons by the local detector variance brought known cameras to 54.423 dB at 4k with an unseen-camera regression. Each of the four EMA endpoints has all 37 native cases, both real fence panels, the three-camera panel and two exact simulated triplets. [Run and image report](../docs/comparisons/unified-frame/source-sampling.md) · [132-endpoint history with 381 bound sources](../docs/performance-history.md) · [Ochanomizu cab](../docs/gfx-green-mesh.md) · [Platform fence](../docs/gfx-qualitative.md)

Measured signed electronic-noise transfer on identical sampled photons in 36 photographs and 36 matched flats. The packed proximal reduced its detector increment from 13.30 to 8.51 percentage points while the upstream network passed more noise. The warm single decoder had 18.24% total site transfer against 17.28% for Quality. Across 14 training RAWs, masked rows and columns showed little shared temporal read noise. Estimating the read variance from the lateral strip lowered unseen-camera PSNR for all three tested models at fixed shot gain. [Noise and dark-margin controls](../docs/comparisons/unified-frame/photographic-response.md)

The 8k source and camera checkpoints remain research weights. Longer single-decoder trajectories continue. The local GB10 packed camera-anchor run reached 5k before its identical L4 migration. The original optimizer and EMA are retained, and the duplicate worker was released.

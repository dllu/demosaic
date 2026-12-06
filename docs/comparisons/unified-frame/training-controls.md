# Detector noise, measured mesh contrast and four training controls

Explicitly teaching where each of two crossing materials ends raised the known-camera mean to 54.401 dB. It also removed the dark pit beside the Ochanomizu cab post. On the 427 photos this model reached 37.206 dB, 0.041 dB below Quality. Its weaker left-cab direction still gives 36% of the ISO 100 contrast. [Source-paired camera and photographic comparisons](../../results/occluded-transfer-2000/paired-primary.json) · [Independent exposure and camera JPEG references](../../results/occluded-transfer-2000/cab-native.png)

| Model | 427 photos | Known cameras | Unseen cameras | Optical 128, supplied / blind | 512-photo SNR difference from Quality, low / middle / high |
| --- | ---: | ---: | ---: | --- | --- |
| Quality | 37.247 | 54.337 | 53.978 | 35.533 after geometric correction / 34.547 | reference |
| Paired lens 2k | 37.207 | 54.370 | 53.784 | 35.610 / 34.193 | −0.228 / −0.264 / −0.235 |
| [Green-reference attention 8k](../../results/green-spectrum-8000/primary.json) | 36.857 | 54.306 | 53.313 | 36.527 / 36.209 | −0.907 / −0.600 / −0.403 |
| [Occluded materials 2k](../../results/occluded-transfer-2000/primary.json) | 37.206 | 54.401 | 53.801 | 35.594 / 34.197 | −0.227 / −0.256 / −0.229 |
| [Balanced gradients 2k](../../results/balanced-tasks-2000/primary.json) | 37.209 | 54.383 | 53.770 | 35.551 / 34.148 | −0.238 / −0.276 / −0.252 |
| [Packed proximal and color gate 7.5k](../../results/packed-prox-7500/primary.json) | 33.060 | 53.126 | 52.548 | 34.622 / 34.238 | −3.842 / −3.029 / −2.738 |

The photo panel measures rendered sRGB PSNR. The known and unseen camera panels measure linear CFA PSNR. Optical 128 uses independent simulated optics and integrated linear RGB. The 512-photo, six-repeat SNR panel uses its historical reference-white conversion. Canonical evaluations use blind optics and IEEE FP32. Registered native replays use the original tiled FP16 policy, embedded lens table and recorded PSF. All models use EMA weights. [Different reference domains on identical exposures](paired-optics.md) · [PSNR history](../../performance-history.md)

## What the detector contributes

On the paired model, a signed decomposition at the actual sensor coordinates shows how much of each cab direction the measured frequency component and the decoder reconstruct. Each row uses an identical DC normalization, so the two components add. At 500 updates the measured component carries almost the entire visible pattern. After 4,000 updates the decoder actively cancels 7–12 percentage points. Swapping the four trained threshold and gain parameters between these checkpoints changes the result by less than a percentage point. [Native contributions with both noise settings and hashes](../../results/unified-repeat-attribution/cab-decomposition.json) · [Intervention programs and crossed weights receipts](../../results/unified-repeat-attribution/experiments.tar.xz)

| Nominal ISO 6400 | Full left | Measured left | Decoder left | Full right | Measured right | Decoder right |
| --- | --- | --- | --- | --- | --- | --- |
| 500 updates | 53.7 / 42.4 | 54.2 / 40.9 | −0.5 / +1.5 | 62.7 / 55.5 | 63.4 / 56.8 | −0.7 / −1.3 |
| 4,000 updates | 44.1 / 31.9 | 51.7 / 38.7 | −7.6 / −6.8 | 51.4 / 43.1 | 61.6 / 55.1 | −10.2 / −12.0 |

Removing the complete spectral coordinate transform at 500 updates leaves just 3.3/5.5% on the left. On 128 independently selected photographs, bypassing the same transform in the 2k model improves high-noise integrated-radiance SNR by only 0.004 dB (paired 95% interval +0.002 to +0.007). Excess repeat variance is 1.56% of Quality MSE. The bypass removes 0.02 percentage points (−0.001 to +0.052). In smooth regions, the bypass gains 0.026 dB (+0.006 to +0.056, 110 sources). This isolates a substantial difference between the neural decoder’s noise response and the much smaller net contribution of the returned frequency band. [Variance, covariance and source-paired intervals](../../results/unified-repeat-attribution/summary.json) · [All six-exposure component measurements](../../results/unified-repeat-attribution/component-rows.json.gz)

A training-only loss now compares half the squared difference between independent reconstructions against the teacher on matched, uncensored exposures. It measures native and four-pixel-averaged variance. The ordinary clean-target losses continue to supervise signal contrast. On a separate training diagnostic, one near-uniform crop produced a tail-gradient norm of 615 on the original objective and 65 using a local photon/read floor. A different microbatch still produced a projected gradient norm above 9,000 after that change. FP16 and IEEE FP32 reproduced the large gradient. Training endpoints for these two prospective controls are pending. [Repeat-variance loss](../../../scripts/training_photo_risk.py) · [Two training patches](../../results/unified-repeat-attribution/training-examples.png) · [Gradient measurements](../../results/unified-repeat-attribution/experiments.tar.xz)

## Native review

| Model | Nominal left / right mesh, two directions (%) | Station-fit left / right (%) | Star width / RGB spread (px) | Peak bright overshoot | Flat green / chroma RMS (DN16) | Crossing leakage 6–12 px, p95 |
| --- | --- | --- | --- | ---: | --- | ---: |
| [Green-reference attention 8k](../../results/green-spectrum-8000/cab-native.png) | 39/25 · 51/45 | 41/44 · 51/49 | 3.868 / 1.005 | 3.37% | 5.22 / 5.54 | 18.70% |
| [Occluded materials 2k](../../results/occluded-transfer-2000/cab-native.png) | 51/36 · 56/50 | 47/37 · 54/48 | 4.100 / 0.655 | 0.71% | 4.28 / 4.24 | 18.53% |
| [Balanced gradients 2k](../../results/balanced-tasks-2000/cab-native.png) | 48/36 · 56/48 | 43/36 · 52/44 | 4.079 / 0.660 | 0.73% | 4.33 / 4.28 | 17.99% |
| [Packed proximal and color gate 7.5k](../../results/packed-prox-7500/cab-native.png) | 22/20 · 40/43 | 43/45 · 55/60 | 3.408 / 0.346 | 6.15% | 56.42 / 68.23 | 21.63% |

At +4 EV the occlusion model shows crossings on both sides of the cab post. The left diagonal remains weaker under both noise profiles. Balanced gradients leave the black pit and thinner right-hand strands. The packed model leaves green and magenta specks even in open cells. The independently exposed ISO 100 RAW and both camera JPEGs differ in exposure, aperture and local contrast. On the larger DSCF3879 platform fence the camera-initialized models draw dark diamonds within openings. The packed model also adds grain to the façade, leaves, and nearly featureless sky. Quality keeps the larger fence cells clearer. [Native cab comparisons](../../gfx-green-mesh.md) · [Platform, foliage, building and sky](../../gfx-qualitative.md)

On the plaque, green-reference attention sharpens the lettering relative to Quality, but retains about one pixel of RGB separation across the six central star edges. The camera-initialized endpoints keep the stars shaded, with wider edges than packaged Unified. The packed model rings around the border. On IFC the 700-ISO reconstruction resolves the pad rim more clearly than at 2500. The packed endpoint leaves speckles in the open sky at every conditioning level. In the separate Q2, Sony and GFX 50R crops, both camera-initialized decoders preserve the fuselage windows and wall seams. The packed model adds colored grain to the concrete and Q2 shadows. Each result directory links the same 37 native cases, raw and JPEG references, and a separate three-camera replay. [Fitted plaque comparison with camera JPEG](full-sensor-registration.md)

## Training and exact targets

Green-reference attention starts with the packaged V7 backbone. The separate 500-update spectral control used a different coordinate convention and reached 36.786/53.638/52.670 dB. The occluded and balanced runs share the paired-lens 500-update optimizer, EMA and weights. One adds censored sub-black inputs and independent material terminations. The other balances the two microbatch gradients in the preceding Adam metric. Their matched unmodified 2k endpoint reached 37.207/54.370/53.784 dB. The packed proximal model forks the scratch 5k state with the learned update and signed green color gate. At 7.5k, the scalar-update control reached 33.042/53.374/52.610 dB and the proximal-only control reached 33.151/53.206/52.565 dB. Adding the signed color gate here costs 0.091 dB on photos against proximal-only. [Original controls](carrier-and-proximal.md) · [Paired training](paired-optics.md)

### Green-reference attention 8k

8,000 cumulative updates, 128,000 examples, 6,730.51 seconds of training on Colab A100. EMA SHA256 `69fb9273fdabb77591bbea7c236b7878f95ad8c9abcdee93495a0796cda3de88`. [Data and recipe](../../results/green-spectrum-8000/training.json) · [Checkpoint and sources](../../results/green-spectrum-8000/checkpoint.json) · [Native ROI, noise and exposure](../../results/green-spectrum-8000/triplets.json) · [Bark, fur, Almaty and Handorf](../../results/green-spectrum-8000/exact-targets.png) · [Plaque](../../results/green-spectrum-8000/plaque.png) · [Platform](../../results/green-spectrum-8000/platform.png) · [Q2, Sony and GFX 50R](../../results/green-spectrum-8000/three-cameras.png) · [IFC 700](../../results/green-spectrum-8000/ifc-iso700.png) · [1600](../../results/green-spectrum-8000/ifc-iso1600.png) · [2500](../../results/green-spectrum-8000/ifc-iso2500.png)

![Green-reference attention 8k, sunflower – noisy, Quality, unified and exact target](../../results/green-spectrum-8000/target-1.png)
![Green-reference attention 8k, dormer – noisy, Quality, unified and exact target](../../results/green-spectrum-8000/target-2.png)

### Occluded materials 2k

2,000 cumulative updates, 16,000 examples, 3,809.65 seconds of training on GB10 and Colab L4. The continuation used 1,500 updates and 2,510.74 seconds. EMA SHA256 `124c2183c18ca8dadea5aa8fc7ff41090c0585e84c0e047078933a13b3ace10e`. [Data and recipe](../../results/occluded-transfer-2000/training.json) · [Checkpoint and sources](../../results/occluded-transfer-2000/checkpoint.json) · [Native ROI, noise and exposure](../../results/occluded-transfer-2000/triplets.json) · [Bark, fur, Almaty and Handorf](../../results/occluded-transfer-2000/exact-targets.png) · [Plaque](../../results/occluded-transfer-2000/plaque.png) · [Platform](../../results/occluded-transfer-2000/platform.png) · [Q2, Sony and GFX 50R](../../results/occluded-transfer-2000/three-cameras.png) · [IFC 700](../../results/occluded-transfer-2000/ifc-iso700.png) · [1600](../../results/occluded-transfer-2000/ifc-iso1600.png) · [2500](../../results/occluded-transfer-2000/ifc-iso2500.png)

![Occluded materials 2k, sunflower – noisy, Quality, unified and exact target](../../results/occluded-transfer-2000/target-1.png)
![Occluded materials 2k, dormer – noisy, Quality, unified and exact target](../../results/occluded-transfer-2000/target-2.png)

### Balanced gradients 2k

2,000 cumulative updates, 16,000 examples, 2,468.62 seconds of training on GB10 and Colab A100. The continuation used 1,500 updates and 1,169.71 seconds. EMA SHA256 `dd8a696ae62ad4634323ae93e74ff832d0e4d462f6224885bf6ec73e1d378fc9`. [Data and recipe](../../results/balanced-tasks-2000/training.json) · [Checkpoint and sources](../../results/balanced-tasks-2000/checkpoint.json) · [Native ROI, noise and exposure](../../results/balanced-tasks-2000/triplets.json) · [Bark, fur, Almaty and Handorf](../../results/balanced-tasks-2000/exact-targets.png) · [Plaque](../../results/balanced-tasks-2000/plaque.png) · [Platform](../../results/balanced-tasks-2000/platform.png) · [Q2, Sony and GFX 50R](../../results/balanced-tasks-2000/three-cameras.png) · [IFC 700](../../results/balanced-tasks-2000/ifc-iso700.png) · [1600](../../results/balanced-tasks-2000/ifc-iso1600.png) · [2500](../../results/balanced-tasks-2000/ifc-iso2500.png)

![Balanced gradients 2k, sunflower – noisy, Quality, unified and exact target](../../results/balanced-tasks-2000/target-1.png)
![Balanced gradients 2k, dormer – noisy, Quality, unified and exact target](../../results/balanced-tasks-2000/target-2.png)

### Packed proximal and color gate 7.5k

7,500 cumulative updates, 120,000 examples, 15,618.55 seconds of training on GB10. The continuation used 2,500 updates and 12,491.27 seconds. EMA SHA256 `c1fa8dc017cc7da59d4a5f6a84ff0a9fefd4e3dd235bb82f83c2db0366b5cea9`. [Data and recipe](../../results/packed-prox-7500/training.json) · [Checkpoint and sources](../../results/packed-prox-7500/checkpoint.json) · [Native ROI, noise and exposure](../../results/packed-prox-7500/triplets.json) · [Bark, fur, Almaty and Handorf](../../results/packed-prox-7500/exact-targets.png) · [Plaque](../../results/packed-prox-7500/plaque.png) · [Platform](../../results/packed-prox-7500/platform.png) · [Q2, Sony and GFX 50R](../../results/packed-prox-7500/three-cameras.png) · [IFC 700](../../results/packed-prox-7500/ifc-iso700.png) · [1600](../../results/packed-prox-7500/ifc-iso1600.png) · [2500](../../results/packed-prox-7500/ifc-iso2500.png)

![Packed proximal and color gate 7.5k, sunflower – noisy, Quality, unified and exact target](../../results/packed-prox-7500/target-1.png)
![Packed proximal and color gate 7.5k, dormer – noisy, Quality, unified and exact target](../../results/packed-prox-7500/target-2.png)

Every triplet above is registered at 100% with the same 96 × 96 sensor coordinates and 0 EV transform in its four columns. The sunflower center and individual roof tiles remain visibly softer than the exact integrated targets. No new 102 MP inference timing was measured for these four endpoints. The separate 1k optical encoder’s TensorRT replay, at identical tile size, overlap and batch, differed by at most 0.17 display codes across the fixed crops. Changing tile context produced a larger difference on the cab. [Matched native replay](../../results/unified-repeat-attribution/engine-native.json) · [Six forced optical inputs](../../results/unified-repeat-attribution/engine-optics.json)

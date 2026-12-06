# Independent electronic noise, subpixel motion and lens conditioning

Three controlled training changes have different effects on restoration. Comparing repeated exposures against the teacher gives the highest known-camera score of these models. Training on translated surfaces gives the best unseen-camera score of the three. Refitting the encoder’s lens-width inputs leaves the fixed photo mean within 0.005 dB of Quality and improves reconstruction when the simulated blur is known. All three lose total SNR to Quality on the independent 512-photo panel. [Optical response on two held-out source sets](optical-response.md) · [Electronic noise transmitted at measured sites](photographic-response.md#how-much-electronic-noise-passes-through-the-trained-model)

| Model | 427 photos, sRGB | Known / unseen, CFA | 128 optical images, supplied CA / blind | 512-photo SNR Δ vs Quality, low / medium / high |
| --- | ---: | ---: | ---: | ---: |
| Quality | 37.247 | 54.337 / 53.978 | 35.533 geometric / 34.547 | reference |
| [Repeat-exposure variance 4k](../../results/repeat-variance-4000/primary.json) | 37.223 | 54.424 / 53.621 | 35.471 / 34.102 | −0.248 / −0.289 / −0.246 |
| [Translated surfaces 6k](../../results/phase-exposures-6000/primary.json) | 37.235 | 54.414 / 53.639 | 35.866 / 34.184 | −0.203 / −0.247 / −0.206 |
| [Fitted PSF columns 8.8k](../../results/psf-channel-8800/primary.json) | 37.243 | 54.342 / 53.612 | 35.514 / 34.154 | −0.206 / −0.247 / −0.225 |

The photo and measured-CFA panels use blind inference and frozen CUDA IEEE FP32 observations. The SNR panel includes six independent noise draws per source. Photo intervals resample photographs. Camera intervals resample four known or five unseen scenes. [PSNR history](../../performance-history.md)

## Matched training comparisons

**Repeat-exposure variance 4k.** A repeat-variance loss compares two independent detector exposures against the teacher’s redraw variance on the same training source. Its matched 4k control follows the same 2k optical-encoder parent. The fixed photo difference from Quality is −0.024 dB (95% interval −0.033 to −0.016). Differences from optical-encoder-4000 are −0.001 / 0.003 / −0.006 dB on photos, known cameras and unseen cameras. [Matched weights and source intervals](../../results/repeat-variance-4000/training-comparison.json) · [Paired differences against Quality](../../results/repeat-variance-4000/paired-primary.json)

**Translated surfaces 6k.** The 6k model learns from subpixel translations before independent CFA sampling. Its camera-sampling comparator and the photographic-material comparator share the same 4k parent. The fixed photo difference from Quality is −0.012 dB (95% interval −0.021 to −0.004). Differences from source-radiance-6000 are 0.002 / 0.012 / 0.058 dB on photos, known cameras and unseen cameras. [Matched weights and source intervals](../../results/phase-exposures-6000/training-comparison.json) · [Paired differences against Quality](../../results/phase-exposures-6000/paired-primary.json)

**Fitted PSF columns 8.8k.** The 800-update calibration trains existing PSF columns in the continuous-noise 8k decoder. It preserves in-focus outputs at a supplied zero blur. The canonical panel estimates the blur internally. The fixed photo difference from Quality is −0.004 dB (95% interval −0.012 to 0.004). Differences from continuous-sensor-8000 are −0.000 / 0.000 / 0.006 dB on photos, known cameras and unseen cameras. [Matched weights and source intervals](../../results/psf-channel-8800/training-with-8k.json) · [Paired differences against Quality](../../results/psf-channel-8800/paired-with-8k.json)

## Native detail and false texture

| Model | Nominal cab, left · right | Station-fit cab, left · right | Star width / RGB spread, px | Bright overshoot | Flat green / chroma RMS, DN16 | Crossing leakage p95 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Repeat-exposure variance 4k](../../results/repeat-variance-4000/cab-native.png) | 47%/32% · 51%/45% | 43%/34% · 49%/42% | 4.07 / 0.66 | 0.74% | 4.23 / 4.16 | 14.3% |
| [Translated surfaces 6k](../../results/phase-exposures-6000/cab-native.png) | 44%/29% · 48%/41% | 42%/34% · 46%/40% | 4.03 / 0.67 | 0.68% | 4.03 / 4.08 | 15.1% |
| [Fitted PSF columns 8.8k](../../results/psf-channel-8800/cab-native.png) | 42%/27% · 46%/41% | 39%/30% · 44%/40% | 3.89 / 0.64 | 0.72% | 4.02 / 4.07 | 17.0% |

The cab values give the two actual wire directions relative to the independent ISO 100 exposure. The right crossing survives much more clearly than in Quality. The weaker direction on the left fades into the dark opening. Under station-fit conditioning a short dark diagonal appears beside the vertical post. The larger platform fence acquires dark shapes inside several openings that are clear in the ISO 100 exposure. Foliage loses small leaf boundaries while the overcast sky stays visually even. Both low-ISO captures differ in aperture and shutter speed. [Main platform inputs](../../gfx-qualitative.md) · [Cab references and camera JPEGs](../../gfx-green-mesh.md)

At +2 EV the plaque rim has cleaner color than Quality, but its raised date, star points and gold strokes remain softer than Unified V7. The native rows above use the embedded lens table. A separate full-frame fitted field gives better star registration. At +4 EV the IFC rim and dark helipad bracing survive more clearly with ISO 700 conditioning than 2500. Fine periodic texture is absent in the open sky at these display exposures. The tests also retain linear tile-shift and sky-transfer measurements. Q2 rock ridges soften, the Sony fuselage stays smooth and the large GFX 50R masonry seam remains distinct. [Full-frame fitted plaque](optical-response.md#native-photographic-comparisons) · [Fixed native registry](../../fixed-qualitative.md)

## Checkpoints, time and native exact targets

Each row shows noisy Malvar, geometrically corrected Quality, the reported EMA and the exact simulated RGB target at identical 96 × 96 native coordinates and 0 EV. The unified models merge many sunflower seeds and roof tiles. The additional fixed targets show bark grooves and dark fur but lose individual hairs, fine clock features in Almaty and Handorf brick texture. Full-frame inference time for these weights has not been measured in isolation.

### Repeat-exposure variance 4k

4,000 updates and 32,000 detector examples in 8,743.57 training seconds on GB10 and Colab L4. The continuation adds 2,000 updates in 4,482.52 seconds. EMA SHA256 `76d998cfea4383e6944e6c3edb0e1ce250d8b6484bb0a705302f5363f8676918`. [Checkpoint and sources](../../results/repeat-variance-4000/checkpoint.json) · [Training recipe](../../results/repeat-variance-4000/training.json) · [Exposure, noise and exact sensor ROIs](../../results/repeat-variance-4000/triplets.json) · [37 native cases](../../results/repeat-variance-4000/fixed-run.json) · [Platform](../../results/repeat-variance-4000/platform.png) · [Cab and camera JPEGs](../../results/repeat-variance-4000/cab.png) · [Plaque](../../results/repeat-variance-4000/plaque.png) · [Exact targets](../../results/repeat-variance-4000/exact-targets.png) · [IFC 700](../../results/repeat-variance-4000/ifc-iso700.png) · [1600](../../results/repeat-variance-4000/ifc-iso1600.png) · [2500](../../results/repeat-variance-4000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/repeat-variance-4000/three-cameras.png) · [Tile shifts](../../results/repeat-variance-4000/grid.json) · [Open sky](../../results/repeat-variance-4000/real-sky-transfer.json) · [Photographic leakage](../../results/repeat-variance-4000/photographic-leakage.json)

![Repeat-exposure variance 4k, sunflower, native noisy, Quality, unified and exact target](../../results/repeat-variance-4000/target-1.png)

![Repeat-exposure variance 4k, dormer, native noisy, Quality, unified and exact target](../../results/repeat-variance-4000/target-2.png)

### Translated surfaces 6k

6,000 updates and 48,000 detector examples in 6,939.39 training seconds on GB10 and Colab A100. The continuation adds 2,000 updates in 2,556.57 seconds. EMA SHA256 `0def215df2b378da956da6aab66bf6c0d70f57a0ff8808d5c1388a41a721baea`. [Checkpoint and sources](../../results/phase-exposures-6000/checkpoint.json) · [Training recipe](../../results/phase-exposures-6000/training.json) · [Exposure, noise and exact sensor ROIs](../../results/phase-exposures-6000/triplets.json) · [37 native cases](../../results/phase-exposures-6000/fixed-run.json) · [Platform](../../results/phase-exposures-6000/platform.png) · [Cab and camera JPEGs](../../results/phase-exposures-6000/cab.png) · [Plaque](../../results/phase-exposures-6000/plaque.png) · [Exact targets](../../results/phase-exposures-6000/exact-targets.png) · [IFC 700](../../results/phase-exposures-6000/ifc-iso700.png) · [1600](../../results/phase-exposures-6000/ifc-iso1600.png) · [2500](../../results/phase-exposures-6000/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/phase-exposures-6000/three-cameras.png) · [Tile shifts](../../results/phase-exposures-6000/grid.json) · [Open sky](../../results/phase-exposures-6000/real-sky-transfer.json) · [Photographic leakage](../../results/phase-exposures-6000/photographic-leakage.json)

![Translated surfaces 6k, sunflower, native noisy, Quality, unified and exact target](../../results/phase-exposures-6000/target-1.png)

![Translated surfaces 6k, dormer, native noisy, Quality, unified and exact target](../../results/phase-exposures-6000/target-2.png)

### Fitted PSF columns 8.8k

8,800 updates and 67,200 detector examples in 8,369.72 training seconds on GB10, Colab A100 and L4. The continuation adds 800 updates in 431.37 seconds. EMA SHA256 `8fe06593a7737fb011573560b2d1c218289f6d2ec5e4a2fc7935ec1999ff7258`. [Checkpoint and sources](../../results/psf-channel-8800/checkpoint.json) · [Training recipe](../../results/psf-channel-8800/training.json) · [Exposure, noise and exact sensor ROIs](../../results/psf-channel-8800/triplets.json) · [37 native cases](../../results/psf-channel-8800/fixed-run.json) · [Platform](../../results/psf-channel-8800/platform.png) · [Cab and camera JPEGs](../../results/psf-channel-8800/cab.png) · [Plaque](../../results/psf-channel-8800/plaque.png) · [Exact targets](../../results/psf-channel-8800/exact-targets.png) · [IFC 700](../../results/psf-channel-8800/ifc-iso700.png) · [1600](../../results/psf-channel-8800/ifc-iso1600.png) · [2500](../../results/psf-channel-8800/ifc-iso2500.png) · [Q2, Sony and GFX 50R](../../results/psf-channel-8800/three-cameras.png) · [Tile shifts](../../results/psf-channel-8800/grid.json) · [Open sky](../../results/psf-channel-8800/real-sky-transfer.json) · [Photographic leakage](../../results/psf-channel-8800/photographic-leakage.json)

![Fitted PSF columns 8.8k, sunflower, native noisy, Quality, unified and exact target](../../results/psf-channel-8800/target-1.png)

![Fitted PSF columns 8.8k, dormer, native noisy, Quality, unified and exact target](../../results/psf-channel-8800/target-2.png)

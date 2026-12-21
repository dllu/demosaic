# Joint Bayer restoration in sensor-frame coordinates

This page covers the **bundled V7 DRUNet** and its controls. For the later NAFNet checkpoint see [Stage 2](../../results/native-nafnet-corpus-v2-optics-024000/report.md) and [both Unified models on identical crops](../unified-stage2/README.md).

This experiment trains one 33,029,163-parameter DRUNet to recover camera-linear RGB from signed generalized Anscombe (GAT) measurements. It targets the previous model’s loss of faint wire crossings, colored noise on dark structures, and errors on partly saturated colors. [Network](../../../src/demosaic/unified_frame.py) · [Predecessor measurements](../unified-physics/README.md)

## Changes to the sensor path

- **One spatially shared conditioning stem.** At each native sensor site, a shared convolution receives the original and optically aligned observations in their actual red, green or blue channels, the CFA color, calibrated clipping bits, red/blue displacement, estimated or supplied channel blur, and sensor coordinates. White balance, the full camera color matrix, shot/read noise and availability of the optical priors enter a per-camera projection. The native Malvar skip and the single RGB residual stay in exact signed GAT through the decoder. [Implementation](../../../src/demosaic/unified_frame.py)
- **A scale that depends only on measured noise.** The signed-GAT anchor has zero offset and is divided by `0.32 + 8 × noise` before the backbone. The RGB residual uses the same factor in the reverse direction. A distant lamp cannot alter the coordinate system of a shadow pixel. The reported intervention measures the remaining signal dependence of the trained network. [Regression tests](../../../tests/test_unified_frame.py)
- **One non-local block inside the bottleneck.** Each query sees an 8×8 window with a two-cell halo for its keys and values at one-eighth sensor resolution. Four heads use normalized query/key features. Subtracting the local mean of the values makes the block preserve constant features. Its projection starts at zero and learns with the rest of the backbone. The feature map returns to the ordinary DRUNet decoder. [Attention operator](../../../src/demosaic/unified_frame.py)
- **One blind field for the exposure.** The estimator samples up to 49 native Bayer patches on a grid anchored to the full visible sensor. It estimates displacement relative to neighboring green sites. A robust weighted fit gives each color first- and third-order radial terms and a regularized translation. Noise, weak edges, inconsistent estimates and saturation reduce the weight of a patch. Overlapping restoration tiles evaluate the same coefficients at their absolute positions. With embedded calibration the lens encoder can adjust the supplied field. With a standalone crop of unknown origin, the model uses a local translation estimate. [Geometry and weights](../../../src/demosaic/frame_geometry.py) · [Tiled inference](../../../src/demosaic/inference.py)

The clipping input uses the half-code boundary for each phase after black subtraction and white normalization. The sensor likelihood reblurs and remosaics predicted radiance. At clipped sites it evaluates the one-sided tail probability. Training includes unequal phase clipping codes and HDR photographs with finite light sources near dark curved detail. Hue and radiance in completely clipped regions remain uncertain. [RAW calibration](../../../src/demosaic/unified_inference.py) · [Exposure simulation](../../../scripts/unified_frame_training.py)

## Initialization and training

The wide-context model supplies the 32,640,960 DRUNet weights. The measured-geometry model supplies the 248,455 lens weights. The new shared stem, camera projection and attention block start with fresh parameters. All 33.03M parameters train together with a fresh AdamW optimizer. Quality and Optical Joint provide additional targets on training exposures, weighted by agreement with the known latent signal. [Trainer](../../../scripts/train_unified_frame.py) · [Starting weights, source archive and data bindings](../../results/unified-frame-v7/launch.json)

Training used 64,000 updates at batch eight. It cycled through the entire native bank of 90,778 QI photographs and 18,156 procedural sources in shuffled order, including the final short shard. Six of sixteen updates draw from this traversal. Additional updates use higher-resolution photographs, measured camera pairs, common-lens observations at different sensor positions, clipped lights, and independent sensor repeats of photographs, flat fields and finite wires. The Ochanomizu, Guangzhou IFC and Union Pacific capture families are reserved for evaluation. The two previous large-input banks contain 6,830 and 2,559 photographs respectively. [Data schedule](../../../scripts/unified_frame_training.py) · [Frozen training source](../../results/unified-frame-v7/training-source.tar.gz)

```bash
.venv/bin/python scripts/train_unified_frame.py RUN \
  --trunk WIDE_FP32_EMA.safetensors --lens GEOMETRY_FP32_EMA.safetensors \
  --bank-root .cache/unified-gat-v1 --steps 64000 --batch 8
```

## Native inference cost

A profile on the GB10 identified a copy of the entire native conditioning feature when the tile already fit the decoder grid. The public implementation skips padding on aligned shapes. At the 1,000-update development checkpoint, the median time for two 512×512 tiles fell from 79.97 to 71.36 ms. The camera-linear output matched bit for bit on 18 embedded and blind CPU/GPU comparisons, covering divisible and non-divisible shapes. The training archive preserves the original operator. Full RAW timings use the public CLI and include decoding and writing. [Development timing and output checks](../../results/unified-frame-v7/padding-development.json) · [Replay program](../../../scripts/benchmark_frame_padding.py)

## Optical controls

A source-disjoint plan fixes 32 simulated lenses with eight photographic patches at known sensor locations for each lens. It compares estimating each patch separately with fitting one field over all eight patches, including genuinely zero-displacement acquisitions. A separate 96-photo test adds a finite light to the same noisy shadow exposure. The Bayer measurements beyond the light are identical. It measures the change in shadow pixels and their error against the known radiance as a function of distance. Checks with the bottleneck attention, camera conditioning or saturation inputs disabled measure reliance on those trained components. The ablations reuse the trained weights. [Source IDs, seeds and exclusions](../../results/unified-frame-v7/physical-controls-plan.json) · [Evaluator](../../../scripts/evaluate_frame_controls.py)

## Completed A100 run

All 64,000 updates completed on a Colab A100-SXM4-40GB in 7,613.16 s (2 h 6 min 53 s). The run processed 512,000 examples, including 192,000 draws traversing the native bank, 64,000 repeat-material examples, and 32,000 each for the other eight training domains. The evaluated FP16-storage EMA has SHA256 `e5919cb653d15a893094201e0de126487fd7f6028a2a9fb12f5eca64d75c6c53`. The FP32 EMA and full optimizer state were recovered separately. [Training receipt](../../results/unified-frame-v7/training.json) · [FP32 EMA](../../results/unified-frame-v7/training-fp32.json) · [A100 benchmark](../../results/unified-frame-v7/a100-benchmark.json)

In the held-out sunflower crop the rust-colored rim becomes more distinct than with geometrically corrected Quality. The target has small individual florets across the dark center that both reconstructions lose. In the second crop, the restored white window frames have less color separation. The exact target resolves horizontal rows of roof tiles that smooth together in the reconstruction. All four columns use the same sensor coordinates, camera transform and 0 EV display. [Source, crop geometry, signed noise conditioning and checkpoint bindings](../../results/unified-frame-v7/triplets.json)

![Native sunflower crop with noisy CFA, corrected Quality, the attention model and the exact target](../../results/unified-frame-v7/target-1.png)

![Native roof and windows with the same columns](../../results/unified-frame-v7/target-2.png)

On the Union Pacific plaque, the bright rim, inset shields and the curves of the gold numerals have clearer boundaries. The three stars retain variations in tone across their faces. The separate camera JPEG renders the background darker and some wreath needles more distinctly. The fully trained attention model's six-edge median width is 2.67 native pixels, compared with 4.13 for Quality plus the same geometric calibration. Median RGB midpoint spread falls from 0.60 to 0.06 px. The largest measured undershoot is 0.28% of the edge height. The six registered transitions have no measured bright overshoot or reversal. The 35% reduction in width falls short of the original 50% target. [Matched RAW crops at +2 EV and camera JPEG](../../results/unified-frame-v7/plaque.png) · [Linear profiles](../../results/unified-frame-v7/star-profiles.png) · [Display profiles including the JPEG](../../results/unified-frame-v7/star-profiles-display.png)

The signed luminance detail that aligns with the registered camera JPEG rises relative to the same EXIF-corrected Quality crop by 24.9% on the date, 15.7% on the gold lettering, 13.3% on the white rim, 12.8% in the wreath and 22.1% on the shields. The calculation projects each region’s band-passed camera-linear luminance onto the same region in the registered JPEG. JPEG sharpening and tone mapping affect its absolute scale. [Six masks, registered correlations, projections and calibration](../../results/unified-frame-v7/plaque-detail.json)

On the ISO 6400 cab panel the right-hand diagonals have clearer spacing behind the horizontal wire. The left panel loses most crossings across its darker half. At nominal conditioning its two directional responses are 8.6% and 7.1% of the ISO 100 reference. On the right they reach 46.1% and 29.1%. Using the station noise fit gives 29.6/40.1% on the left and 49.8/50.4% on the right. The ISO 100 capture differs in aperture and exposure. The larger platform fence diamonds and building supports are visible, and the overcast sky looks smooth at the registered +2 EV display. Foliage retains larger leaf contours while losing their fine surface detail. [Cab, both noise profiles and both camera JPEGs](../../results/unified-frame-v7/cab.png) · [Platform fence, building, foliage and sky](../../results/unified-frame-v7/platform.png) · [Directional measurements](../../results/unified-frame-v7/cab-contrast.json)

Across the full 427-photo panel the attention model scores 36.805 dB. Known and unseen camera scenes score 53.132 and 52.832 dB. The paired differences from Quality are −0.442, −1.205 and −1.147 dB respectively. Across the separate 128 photographs with simulated lateral CA, the unified result gains 1.20 dB in linear PSNR over Quality with geometric CA correction (36.73 versus 35.53 dB). The independent 512-source test favors Quality at every noise level. The attention model's total SNR differences are −0.81, −0.57 and −0.40 dB. [Primary panels and paired intervals](../../results/unified-frame-v7/paired-primary.json) · [Simulated optics](../../results/unified-frame-v7/optical.json) · [Independent repeat exposures](../../results/unified-frame-v7/confirm-snr.json)

At IFC, the rim forms a more continuous pair of arcs at conditioning ISO 700 and 1600, with less mottling on the deck. The ISO 2500 open-sky crops show broad diagonal color variation at +4 EV. The camera JPEG is too dark and grainy to resolve the origin of that variation. In the exact targets, bark fissures remain distinct but small fur strands soften. The Handorf half-timber edges and wheel keep their shape, while the Almaty patterned dome loses its small colored elements. On synthetic flat fields, green and chroma high-pass RMS fall from 8.23/8.23 DN16 in the short material branch to 4.92/5.06 in the attention endpoint. Quality reaches 3.91/3.75. [ISO 700](../../results/unified-frame-v7/ifc-iso700.png) · [ISO 1600](../../results/unified-frame-v7/ifc-iso1600.png) · [ISO 2500](../../results/unified-frame-v7/ifc-iso2500.png) · [Exact architectural, bark and fur targets](../../results/unified-frame-v7/exact-targets.png) · [Amplified flat residuals](../../results/unified-frame-v7/flat-nulls.png)

The synthetic finite crossings expose false texture. In the continuing-wire/other-texture example the reconstruction adds a high-contrast diagonal lattice over the second material. Across 96 crossings the 95th-percentile absolute exterior transfer at 6–12 pixels is 19.88%, compared with 4.53% for Quality. It is 11.87% versus 5.63% for an isolated boundary and 5.96% versus 5.67% on the photographic backgrounds. The photographed lattice and doorframe sharpen, but faint texture over the foreground and the thin feature near the upper boundary can disappear. [Finite wire crossings with exact targets](../../results/unified-frame-v7/crossing-leakage.png) · [Perturbation measurements](../../results/unified-frame-v7/crossing-leakage.json) · [Photographic boundaries](../../results/unified-frame-v7/photographic-leakage.png)

Across four registered 512×512-pixel regions of IFC sky, the camera-linear chroma RMS between 4- and 16-pixel Gaussian scales is 0.326, 0.501 and 1.240 DN16 at conditioning ISO 700, 1600 and 2500. Quality measures 0.090, 0.008 and 0.012. Holding the Bayer array fixed and increasing tile overlap by 16 or 32 pixels changes this component by an average of 0.044 DN16 at ISO 2500. Most of the variation persists across tilings. The test measures dependence on the reconstruction and tile policy. This single dark exposure has no clean sky reference. [All native regions, grids and checkpoint hashes](../../results/unified-frame-v7/open-sky-grid.json) · [Band definition and replay](../../../scripts/audit_spectral_tile_grid.py)

On the Leica Q2 crop, the bright edge along the dark rock has less blue/yellow separation. The Sony fuselage remains smooth, and its window outlines stay close to the two reference methods. Fine concrete grain is visible in both GFX 50R crops. These photographs provide a check on different cameras, without exact radiance targets. [Six native Q2, Sony and GFX 50R crops](../../results/unified-frame-v7/three-cameras.png)

## What the sensor and bottleneck contribute

With the same trained weights, disabling the attention projection barely changes the cab or helipad. The largest difference across eight cab measurements is half a percentage point. The helipad rim responses at conditioning ISO 700/1600/2500 are 0.948/0.953/0.996 with attention and 0.949/0.953/0.995 without it. Much of the recovered structure comes from the rest of the model. [Same-weight native comparison](../../results/unified-frame-v7/controls/attention-native.png) · [Cab ablation](../../results/unified-frame-v7/controls/attention-cab.json) · [IFC rim and sky](../../results/unified-frame-v7/controls/ifc.json)

Sharing the lens across sensor-frame locations reduces blind red/blue displacement error on 24 displaced lenses from 0.538/0.718 px to 0.491/0.664 px. On eight zero-displacement lenses it reduces error from 0.112/0.136 to 0.065/0.058 px. On the actual plaque exposure the blind fit differs from the embedded radial field by 0.784/0.183 px RMS, averaging over the visible sensor. Its red curve stays much closer to zero than the manufacturer calibration. The embedded calibration remains preferable when available. [Paired simulated geometry](../../results/unified-frame-v7/controls/paired-controls.json) · [Real blind fields against manufacturer calibration](../../results/unified-frame-v7/real-radial.png) · [Full-CLI native prior ablation](../../results/unified-frame-v7/plaque-prior-ablation.png)

In the controlled lamp intervention the Bayer pixels more than 64 pixels from the added light are identical. Their reconstructed change is 1.91 DN16 RMS, compared with 20.81 for the wide-context parent and 15.95 for Quality. The 6× headroom score improves from 36.86 dB in the wide parent to 40.04 dB here. Quality still scores 41.28 dB. Removing detector clipping flags raises its mean absolute error from 0.5995 to 0.8279. On the separate real white ornament core the model renders sRGB8 (135, 201, 255), visibly cyan. Quality renders white. The unsaturated blue point is (0, 0, 231), versus Quality's (0, 0, 251). [One-sided sensor controls](../../results/unified-frame-v7/controls/paired-controls.json) · [Headroom panel](../../results/unified-frame-v7/headroom.json) · [Native ornament cores](../../results/unified-frame-v7/ornament-lights.png) · [Raw and display probes](../../results/unified-frame-v7/ornament-lights.json)

## Full endpoints and costs

| Model | 427 photographs / known cameras / unseen cameras (dB) | 128 photos with simulated CA (linear dB) | 512-photo total SNR Δ vs Quality, low / middle / high (dB) |
|---|---|---|---|
| Quality | 37.247 / 54.337 / 53.978 | 34.55 | Reference |
| [Direct CA](../../results/direct-ca-v1/primary.json) | 33.292 / 52.774 / 51.813 | 39.57 | -3.57 / -2.43 / -1.75 |
| [Spectral CA](../../results/spectral-ca-measured-v1/primary.json) | 37.094 / 54.194 / 53.767 | 36.33 | -0.08 / -0.02 / -0.08 |
| [Optical Joint](../../results/ca-optical-joint-v1/primary.json) | 37.245 / 54.336 / 53.909 | 36.98 | 0.17 / 0.18 / 0.17 |
| [Wide-context parent](../../results/unified-physics-wide-v4/primary.json) | 36.111 / 53.702 / 52.960 | 36.51 | -1.43 / -0.97 / -0.75 |
| [Lens parent](../../results/unified-physics-geometry-v5/primary.json) | 35.540 / 53.908 / 53.256 | 36.59 | -2.02 / -1.26 / -0.80 |
| [Sensor-repeat control](../../results/unified-physics-repeats-v6/primary.json) | 35.518 / 53.737 / 53.492 | 36.58 | -2.15 / -1.33 / -0.87 |
| [Sensor-frame DRUNet](../../results/unified-frame-v7/primary.json) | 36.805 / 53.132 / 52.832 | 36.73 | -0.81 / -0.57 / -0.40 |

| Model | Nominal left (%) | Nominal right (%) | Station-fit left (%) | Station-fit right (%) |
|---|---|---|---|---|
| Quality | 6.0 / 7.6 | 18.8 / 12.4 | 15.0 / 16.6 | 24.3 / 19.9 |
| Optical Joint | 76.9 / 65.5 | 68.9 / 72.5 | 69.1 / 56.6 | 68.3 / 69.6 |
| Wide-context parent | 22.9 / 23.9 | 54.9 / 42.5 | 23.4 / 27.2 | 53.0 / 46.8 |
| Lens parent | 21.4 / 28.7 | 50.9 / 43.3 | 18.1 / 26.4 | 45.6 / 46.7 |
| Sensor-repeat control | 18.2 / 17.6 | 49.4 / 49.1 | 20.5 / 26.3 | 48.8 / 60.4 |
| Sensor-frame DRUNet | 8.6 / 7.1 | 46.1 / 29.1 | 29.6 / 40.1 | 49.8 / 50.4 |

| Model | At 1× / 2.5× / 6× headroom (dB) | Colored-highlight MAE at 2.5× |
|---|---|---|
| Quality | 42.04 / 42.17 / 41.28 | 0.0073 |
| Wide-context parent | 40.39 / 38.80 / 36.86 | 0.0101 |
| Lens parent | 39.52 / 38.35 / 36.98 | 0.0106 |
| Sensor-repeat control | 39.47 / 38.16 / 36.02 | 0.0111 |
| Sensor-frame DRUNet | 41.31 / 41.02 / 40.04 | 0.0092 |

The paired GB10 CLI measurements include decoding a 102 MP RAW, calibration, inference, blending and TIFF export. Embedded and blind orders reverse between cycles. Their small timing difference is within the variation of full exports. The separate final padding test reproduces the frozen model bit for bit on all 18 comparisons. Its short timings include competing local evaluation work. [Individual CLI timings and tile policies](../../results/unified-frame-v7/timings.json) · [Frozen-versus-optimized outputs](../../results/unified-frame-v7/padding-final.json)

| Standalone CLI | 102 MP cab frame (s) | 475×244 plaque ROI (s) |
|---|---|---|
| Quality | 38.73 | 4.81 |
| unified-frame-v7 | 36.60 | 3.19 |
| unified-frame-v7 (blind) | 34.85 | 3.31 |

The sensor-frame model improves detail where the Bayer measurements support it and reduces distant highlight interference. Quality retains better ordinary-photo SNR, the darkest sky is smoother, and the optical joint model retains considerably more of both cab wire families. The measured strengths support using the unified checkpoint for research on calibrated optical restoration. [Version history](../../performance-history.md) · [Linear SNR on the full 427-photo archive](../../results/unified-frame-v7/linear-427.json) · [Complete native replay receipt](../../results/unified-frame-v7/fixed-run.json) · [A100 and resumable state bindings](../../results/unified-frame-v7/compute.json) · [Parameter updates by group](../../results/unified-frame-v7/trainable-update.json)

The packaged `--mode unified` selects this 64k attention EMA. The wheel and source distribution each contain one Unified checkpoint. A clean offline wheel installation reproduced the model binding and wrote a three-channel uint16 TIFF through the normal CLI on CPU. [Build and inference receipt](../../results/unified-frame-v7/package-check.json) · [Equal-trajectory green-spectrum comparison](spectrum.md)

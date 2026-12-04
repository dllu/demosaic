# Spectral CA with a measured boundary for each wire

The boundary model recovers **64–87% of the independent ISO 100 wire contrast** on the dark Ochanomizu cab. On the Union Pacific plaque, the six star edges average **3.39 native pixels**, with 0.064 pixel RGB midpoint spread. The model preserves the shadows within the stars. The remaining errors are easiest to see on the right cab mesh, where some crossings are too round and carry purple-green variation.

Quality remains the general denoising choice and Direct CA retains its advantage on fine optically blurred edges. The boundary checkpoint is available for photographs where recovering a faint mesh is worth the risk of extending a wire into an adjacent surface. Its average camera-linear SNR beats Quality at all three noise levels on 512 independent photographs. Controlled wire endings and the actual right cab crop still show errors.

![Native Ochanomizu cab meshes, plaque stars and date, platform fence and overcast sky](../../results/spectral-ca-boundary-v1/camera-comparison.png)

The cab RAW panels use DSCF3842 at ISO 6400 and +4 EV. DSCF3835 at ISO 100 and f/5.6 is a different exposure. Its aperture, exposure time and moving subjects differ. For the plaque, DSCF3689 and its own camera JPEG share the exposure. The RAW rendering is at +2 EV. The platform fence and overcast sky use DSCF3879 at +2 EV and the independent DSCF3880 reference. None of these captures, their JPEGs or their siblings entered training. [Native coordinates, exposure, noise profiles, hashes and references](../../results/spectral-ca-boundary-v1/camera-comparison.json)

## What the model estimates

Each orientation has two competing explanations for an apparent line at a pixel. The line can continue across the neighborhood, or it can end on one side of a boundary. The model evaluates 64 straight boundary placements and the two cases where the line is present everywhere or absent everywhere. It uses the local covariance and noise variance of actual Bayer measurements. For red and blue it also compares absent modulation, the green modulation at the local color ratio, and independent signed modulation. It combines these probabilities with the directional support learned on matched-photon interventions. The radial red and blue displacements are evaluated at each sensor position. The photographic denoiser sees the residual CFA in two orientations. The calibrated optical inverse also receives the original detector values.

The component checkpoint is `5e1a79a34b1b314bd4ceae9d63f4a6c785f349986b90c75edc56c3e4151fe5ff`. Its three trained parents are the spatial photographic denoiser, directional support module and chromatic optical readout. Combining their EMA weights required zero additional optimizer updates. The four training runs used the QI/procedural training bank, simulated calibrated optics, noise, and finite colored patterns. The first three also used the training-only paired RAW split. The trained optical targets reduce the Gaussian blur sigma by 0.45 sensor pixel before pixel integration and retain above-ADC radiance. [Checkpoint identities and policy](../../results/spectral-ca-boundary-v1/composition.json) · [Parent studies, timings, negative results and native triplets](../spectral-support/README.md) · [Frozen estimator, assembly and development alternatives](../../results/spectral-ca-boundary-v1/composition-source.tar.xz) · [Frozen evaluation and native rendering code](../../results/spectral-ca-boundary-v1/evaluation-source.tar.xz) · [Failure replay and benchmark sources](../../results/spectral-ca-boundary-v1/supplemental-source.tar.xz)

## Cab contrast and plaque edges

| Fixed native ROI | Quality | Released Spectral CA | Chromatic support | Boundary model |
| --- | ---: | ---: | ---: | ---: |
| Left, nominal ISO 6400 | 6.0 / 7.6% | 71.3 / 66.2% | 62.5 / 49.8% | **87.0 / 73.4%** |
| Right, nominal ISO 6400 | 18.8 / 12.4% | 92.6 / 90.1% | 69.3 / 55.3% | **83.8 / 87.3%** |
| Left, transferred noise profile | 15.0 / 16.6% | 67.3 / 60.0% | 59.7 / 47.3% | **76.6 / 63.7%** |
| Right, transferred noise profile | 24.3 / 19.9% | 86.4 / 84.4% | 67.0 / 54.1% | **76.7 / 80.0%** |

Each entry gives the two directions of green-channel contrast, phase-registered using the input and reference. Differences in exposure are normalized by the local mean. On the left, several faint crossings disappear at the diagonal rail. The right retains rows of dark rounded openings. The direction and phase match the measured signal better than Quality on both sides. The independent reference resolves thinner, more continuous strands. In 16 overlapping 64×64 windows the left weaker direction falls below 50% in six windows under either prior, reaching 16% with transferred noise. Every tested right-hand window clears 50% in both directions. [Both priors, both JPEGs and ISO 100](../../results/spectral-ca-boundary-v1/cab.png) · [Whole ROI, 64×64 windows and harmonics](../../results/spectral-ca-boundary-v1/cab-contrast.json) · [Crossing shapes](../../results/spectral-ca-boundary-v1/wire-crossings.png) · [Reprojection to measured red, green and blue photosites](../../results/spectral-ca-boundary-v1/cab-detector-color.json)

We also checked the right-hand crop against photosites from the *same* ISO 6400 exposure. On the first wire direction the measured in-phase red, green and blue amplitudes are 13.5%, 16.3% and 14.4% of their respective local means. The boundary reconstruction gives 18.6%, 23.3% and 18.9%, after projection back to the detector. The released model gives 27.9%, 26.3% and 29.4%. The independent ISO 100 frame and the noisy frame support the existence of both wires. Their measurements also show why strong contrast alone cannot certify local shape or color. [Both guide-green phases, directions and sensor noise estimates](../../results/spectral-ca-boundary-v1/cab-detector-color.json)

The plaque's central star row gives 4.19 pixels with geometrically corrected Quality, 3.81 with released Spectral CA, 3.39 with the boundary model, and 3.22 with Direct CA. The new model's maximum dark and bright excursions on this row are 0.58% and 1.55% of the edge amplitude. Across sensor rows 3599–3603 the five mean widths are 4.38, 3.99, 3.39, 3.08 and 2.58 pixels. Every row is sharper than released Spectral CA and geometric Quality. Direct CA is sharper on all five. The reduction versus geometric Quality is 12–19% across the rows. Native comparison shows stronger definition in the date, the white border and the small shields. The wreath retains less fine texture than the camera JPEG. [Geometric Quality, boundary model and matched camera JPEG](../../results/spectral-ca-boundary-v1/plaque-side-by-side.png) · [RGB profiles on the same linear scale](../../results/spectral-ca-boundary-v1/plaque-profiles.png) · [Radiometric provenance](../../results/spectral-ca-boundary-v1/plaque-comparison.json) · [Five measured rows](../../results/spectral-ca-boundary-v1/native-checks.json) · [Lettering, wreath and star interior shading](../../results/spectral-ca-boundary-v1/plaque-regions.json)

## False texture

We changed the photons only on one side of a simulated optical boundary and verified identical RAW values in the tested exterior. Across 96 finite scenes the new model recovers 97.6% of true interior contrast and transfers 6.5% of it into the first 6–12 pixels of unchanged detector measurements. At 96 crossings where one wire continues, it recovers 99.2% inside and transfers 6.5% outside. Quality gives 0.9% and 0.8% exterior transfer. Released Spectral CA gives 13.1% and 17.2%. The directional parent is more conservative at the crossing (5.0% exterior and 81.6% interior). False continuation is reproducible even though the unperturbed overcast sky looks smooth.

![Native noisy input, exact green channel, Quality and the boundary model where just one family of wires continues](../../results/spectral-ca-boundary-v1/crossing-leakage.png)

![Signed contrast transferred into unchanged measurements in two different boundary geometries](../../results/spectral-ca-boundary-v1/boundary-transfer.png)

[Source-wise uncertainty and distances](../../results/spectral-ca-boundary-v1/boundary-transfer.json) · [Finite-pattern observations](../../results/spectral-ca-boundary-v1/coupled-leakage.json) · [Crossings](../../results/spectral-ca-boundary-v1/crossing-leakage.json) · [Transfer between colors](../../results/spectral-ca-boundary-v1/chromatic-transfer.json)

The false-color test injects a pattern in one sensor color while preserving every other detector value. For a pure green pattern, Quality returns 72.8% in green, 15.3% in red and 16.8% in blue. The boundary model returns **80.6% in green, 15.9% in red and 16.6% in blue**. The released spectral model transferred 54% into red and 61% into blue. The boundary model also reduces off-channel response to pure red and blue, although its true blue response drops to 43.6% versus 47.0% in Quality. Controlled color transfer and the visible color of the real cab answer different questions. [Channel-wise responses, tails and source intervals](../../results/spectral-ca-boundary-v1/chromatic-transfer.json) · [Earlier models](../../results/spectral-ca-directional-v4/chromatic-transfer.json)

We also inserted six confined patterns into each of two *real* sky RAW crops while leaving the other side untouched. In the unchanged 6–12 pixel band the boundary model transfers +0.32% in the Ochanomizu overcast sky and −0.12% in the dark IFC sky. Quality gives +0.55% and +0.90%. The false continuations in the synthetic crossing test are larger. [Real sky interventions, spatial bands and baseline replays](../../results/spectral-ca-boundary-v1/real-sky-transfer.json)

On 96 uniform or gently sloped surfaces, green high-pass RMS falls from 3.91 DN16 in Quality to 3.40 DN16. The strongest accidental sinusoid on each surface has a slightly heavier tail, with a 95th percentile of 2.07 DN16 versus 1.50. The amplified native residuals show grain and mottling. When texture from one photograph is placed next to an unrelated photograph, the high-pass change 6–12 pixels into the unchanged background rises from 5.30 to 5.69 DN16. On a smooth background it rises from 3.10 to 3.47 DN16. Average signed transfer into the unrelated photograph falls from 3.32% to 2.14%, while the 95th-percentile magnitude rises from 5.67% to 9.02%. Both the average and the worst locations matter here. [Flat fields and residual crops](../../results/spectral-ca-boundary-v1/flat-nulls.png) · [Noise and spectral peaks](../../results/spectral-ca-boundary-v1/flat-nulls.json) · [Photographic boundary crops](../../results/spectral-ca-boundary-v1/photographic-leakage.png) · [64 photographic cases](../../results/spectral-ca-boundary-v1/photographic-leakage.json)

On the separate two-sided wire-gap control the new model recovers 64.3% of intact modulation versus 19.4% with Quality. The *absolute* gap response is 6.92% versus 1.55%. This control also varies the gap size, phase and surface brightness. [Exact wire targets and outputs](../../results/spectral-ca-boundary-v1/wires.json)

## Denoising and independent cameras

| Comparable fixed panel | Quality | Released Spectral CA | Chromatic support | Boundary model |
| --- | ---: | ---: | ---: | ---: |
| 427 photographs, sRGB PSNR | 37.2475 | 37.0937 | 37.3793 | **37.3803** |
| Four known camera scenes, CFA PSNR | 54.3371 | 54.1943 | **54.3516** | **54.3500** |
| Five unseen camera scenes, CFA PSNR | 53.9783 | 53.7666 | **53.9885** | **53.9874** |

The boundary model improves sRGB PSNR on 426 of 427 photographs. The mean gain over Quality is +0.133 dB (paired 95% interval +0.127 to +0.139). Relative to the same target, the difference in linear PSNR equals the difference in total linear SNR. It improves by **+0.114 dB** overall (+0.109 to +0.120), with a positive interval in every condition. The ISO 12800 gain is +0.069 dB, the shadow gain +0.052, and the highlight gain +0.004. The camera means improve by +0.013 and +0.009 dB, with wins on two of four known and three of five unseen scenes. Both camera intervals include zero. Individual unseen-camera differences range from −0.053 dB on the stick figurine to +0.077 dB on Coulicoco. [All source and camera comparisons](../../results/spectral-ca-boundary-v1/paired-primary.json) · [Linear SNR by condition](../../results/spectral-ca-boundary-v1/linear-427.json) · [Checkpoint and observations](../../results/spectral-ca-boundary-v1/primary.json)

### Confirmation on 512 additional photographs

We froze the source IDs, native crops, exposure, CFA, camera transforms and analysis before evaluating this panel. It excludes every photographic source from the 427-photo panel, the earlier 64-source SNR study and the named optical and highlight controls. Each photograph supplies six independent Poisson/read-noise draws at each level, for 9,216 observations. All three mean total-SNR gains remain positive after accounting for the three comparisons. Random-only SNR measures variation between repeated reconstructions. Total SNR also charges the reconstruction for biased or missing detail. [Frozen panel](../../results/spectral-ca-boundary-v1/confirm-snr-plan.json) · [Per-source results, hashes and uncertainty](../../results/spectral-ca-boundary-v1/confirm-snr.json)

| Noise | Quality total SNR | Boundary total SNR | Paired gain, simultaneous 95% interval | Random-only SNR gain | Sources improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | 30.801 dB | 30.896 dB | +0.096 [+0.076, +0.114] dB | +0.167 dB | 434 / 512 |
| Middle | 28.466 dB | 28.525 dB | +0.059 [+0.039, +0.073] dB | +0.161 dB | 427 / 512 |
| High | 25.597 dB | 25.634 dB | +0.036 [+0.019, +0.050] dB | +0.147 dB | 426 / 512 |

The original 64-source repeat experiment also favored the boundary model at each noise level, with intervals crossing zero at middle and high noise. The confirmation was run once at the fixed size of 512 sources. Both results remain available. [64-source repeat experiment](../../results/spectral-ca-boundary-v1/repeat-snr.json)

### Inspecting the largest photographic regressions

In the 512-source panel the largest total-SNR loss at every noise level is a Mazda dashboard dial, with green markings on black. Its losses are 2.20, 2.64 and 1.84 dB as noise rises. Three, three and four sources respectively lose over 0.5 dB. We selected the three largest high-noise losses and the middle-ranked source for a native replay. The GB10 produces different Poisson draws to the A100 with the same seeds. Source pixels, camera, exposure and CFA are identical. The two original score columns in the receipt preserve the A100 results. Every local ablation uses exactly the same GB10 detector bytes. [Per-source scores on the original panel](../../results/spectral-ca-boundary-v1/confirm-snr.json) · [Replayed observations, ranks and source credits](../../results/spectral-ca-boundary-v1/snr-failure-crops.json)

![Native high-noise reconstructions, including the worst three sources and a middle-ranked comparison](../../results/spectral-ca-boundary-v1/snr-failure-crops.png)

On the dial, turning off spectral separation changes the high-noise loss by less than 0.001 dB. The original Quality backbone, run on the transposed Bayer grid alone, loses 3.88 dB relative to its original orientation. Averaging the views loses 1.79 dB. The amplified residual shows an arc around the green zero on the black surface. A bird against a green background also loses 1.41 dB from the two-view average. The tire photograph shows a different failure. With the full model it loses 1.29 dB. Removing the spectral bands reduces the loss to 0.11 dB. In the native crop the ribs are stronger and more regular than the exact target. [Original and transposed backbone separately](../../results/spectral-ca-boundary-v1/snr-failure-views.json) · [Matched six-exposure residual crops](../../results/spectral-ca-boundary-v1/snr-failure-residuals.png) · [Linear residual scale and errors by color](../../results/spectral-ca-boundary-v1/snr-failure-residuals.json)

On the same four crops we also compared the two backbone views to the measured CFA. A single least-squares weight per exposure, constrained to [0, 1], assigns zero weight to the transpose for the high-noise dial and bird in all six draws. An independent repeat and the exact three-channel target make the same choice. On the tire, the observed CFA gives the transpose 0.33 weight on average, compared with 0.12 from the exact target. This diagnostic uses selected 104×104 regions and leaves the spectral overshoot on the tire unresolved. [Per-exposure choices, independent reads and exact-target comparison](../../results/spectral-ca-boundary-v1/snr-failure-view-risk.json)

We transferred this weighting rule without further fitting to the earlier, disjoint 64-photo repeat panel, using the joint model’s actual residual CFA as its input. Relative to the final fixed-view model, total SNR changed by +0.011, +0.025 and +0.006 dB at increasing noise. Each paired 95% interval spans zero. Only 20 of 64 high-noise source means improve. Both views still have to run. These results support keeping the published checkpoint and inference policy together. [Transfer study and source-level uncertainty](../../results/spectral-ca-boundary-v1/view-risk-repeat.json) · [All six-draw measurements](../../results/spectral-ca-boundary-v1/view-risk-repeat-observations.json.gz) · [Executed diagnostic](../../results/spectral-ca-boundary-v1/view-risk-source.py.xz)

## Sky, foliage and exact native targets

The fixed platform overcast sky differs from Quality by 0.0275 of one 8-bit code RMS. Foliage keeps its broad shadows. The bracket holes remain soft. The coarse chain link has more regular openings than the released spectral rendering. The Guangzhou IFC helipad rim is faint at +4 EV and becomes softer as conditioning rises from ISO 700 to 2500. The sky appears even, with no obvious repeating pattern outside the tower. Shifting the tiling grid changes the three IFC grid crops by 3.26, 3.34 and 3.17 DN16 RMS. Changing overlap on the cab changes right-side contrast from 83.8 / 87.3% to 79.9 / 84.1% across the tested alignments; it remains above 50% on both sides and profiles. [Platform](../../results/spectral-ca-boundary-v1/platform.png) · [IFC ISO 700](../../results/spectral-ca-boundary-v1/ifc-iso700.png) · [1600](../../results/spectral-ca-boundary-v1/ifc-iso1600.png) · [2500](../../results/spectral-ca-boundary-v1/ifc-iso2500.png) · [Tile placement control](../../results/spectral-ca-boundary-v1/native-grid-sensitivity.json)

The exact native bark, fur, Almaty rooftop and Handorf façade crops score 30.091, 33.952, 27.997 and 27.584 dB in the fixed 8-bit display. Quality gives 30.056, 33.936, 27.956 and 27.581 dB. Both models lose individual hairs and the smallest façade lettering. The comparison with a compiled photographic backbone covers all 37 regions. The largest regional 99th-percentile discrepancy is 10.30 DN16 in linear RGB and one displayed code. The Q2/Sony/GFX50R gallery has separate checkpoint coverage. [Exact targets](../../results/spectral-ca-boundary-v1/exact-targets.png) · [Fixed replay](../../results/spectral-ca-boundary-v1/fixed-run.json) · [Inspected crops and verified hashes](../../results/spectral-ca-boundary-v1/native-viewing.json) · [TensorRT replay](../../results/spectral-ca-boundary-v1/compiled/fixed-run.json) · [Engine parity](../../results/spectral-ca-boundary-v1/compiled/native-parity.json)

On 128 held-out photographs with a simulated lens, exact camera-linear PSNR against the sharper pixel-integrated target is 35.919 dB for the boundary model, 34.665 for geometrically corrected Quality and 34.692 for Direct CA. The optical replay retains the historical public FP16 Quality baseline and records its matrix precision. On 48 procedural controls, geometric Quality leads 57.776 to 57.691 dB. Median signed transfer in the 0.125–0.25 and 0.25–0.375 cycles/pixel bands measures 0.797 / 0.478 for the boundary model, 0.656 / 0.318 for geometric Quality and 0.850 / 0.547 for Direct CA. At sixfold exposure the boundary model improves rendered PSNR by 0.17 dB over Quality, with a small increase in colored-highlight error (0.02713 versus 0.02710). [Radiance with optical blur and sensor clipping](../../results/spectral-ca-boundary-v1/physical-optics.json) · [Frequency bands and uncertainty](../../results/spectral-ca-boundary-v1/frequency.json) · [Highlight headroom](../../results/spectral-ca-boundary-v1/headroom.json)

### Native optical comparisons

Each row uses the same native 96×96 region at (16,16), RGGB, 0 EV display and the same color transform across noisy CFA, geometric Quality, the boundary model and exact integrated target. The first source (`49532c6d803139b3503ff0e518d20c8362eee177`) uses shot 5.37343e−5, read variance 6.02619e−9. The second (`7d1709a77030a49ab0863ba15346b891041da69f`) uses shot 8.46524e−6, read variance 5.20335e−10. The window frame separates more clearly and false color around the flower edge diminishes. Fine surface marks and individual flower elements still merge. [Source rectangles, camera parameters, optical field and exact comparisons](../../results/spectral-ca-boundary-v1/optical.json) · [Photograph credits and licenses by source ID](../../credits/README.md)

![Native optical comparison of the flower](../../results/spectral-ca-boundary-v1/target-1.png)
![Native optical comparison of the window](../../results/spectral-ca-boundary-v1/target-2.png)

## End-to-end inference time

Each entry is the median of three fresh CLI processes on the GB10. The six methods rotated through the same 102 MP cab RAW and the same 475×244 plaque ROI. Wall time includes decoding, checkpoint loading, camera noise and optical calibration, reconstruction, the 16-bit TIFF and JSON writes, and process exit. TensorRT plans were already compiled. All 384 full-frame backbone tiles executed in both the encoder and trunk for the two-view TensorRT models.

| Reconstruction | 102 MP cab | Plaque ROI |
| --- | ---: | ---: |
| Quality | 31.08 s | 4.55 s |
| Released Spectral CA | 29.16 s | 5.73 s |
| Chromatic support, PyTorch | 57.40 s | 7.02 s |
| Chromatic support, TensorRT backbone | 42.20 s | 6.64 s |
| Boundary model, PyTorch | 62.61 s | 7.39 s |
| Boundary model, TensorRT backbone | 45.81 s | 6.79 s |

The faster boundary implementation still takes 47% longer than Quality on the full frame. It preserves the two residual views and the calibrated optical estimator evaluated on the native crops. [All 36 exports with individual sidecars](../../results/spectral-ca-boundary-v1/timings.json) · [Runtime versions, source hashes and verified engine execution](../../results/spectral-ca-boundary-v1/benchmark-environment.json)

## Running this checkpoint

From the repository checkout with the CA extra installed, pass the component through the normal inference command.

```bash
.venv/bin/demosaic infer input.raf restored.tiff --mode spectral-ca \
  --spectral-checkpoint src/demosaic/weights/spectral-ca-boundary.safetensors
```

The TIFF sidecar identifies the weights and lens calibration. The optional `--spectral-engine-dir .cache/spectral-engines` compiles the photographic backbone on the current GPU. [Setup, metadata and output scaling](../../usage.md)

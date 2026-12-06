# Training on four Bayer patterns and narrowing the decoder

Training the 33.03M decoder on four Bayer arrangements narrows the real plaque stars to 2.96 px and improves fine lettering and foliage. Its mean PSNR on 427 photographs is 37.252 dB versus 37.247 dB for Quality (paired 95% interval on the difference −0.006 to +0.016 dB). A rank-four approximation to the same trained change brings repeat-only SNR close to Quality at all three noise levels and gives 37.247 dB on the photos. Both models lose general photographic PSNR to their circular-pupil parent, recover less than half of the faint cab diagonal, and have higher measured wire leakage than Quality. The 32k PSF decoder leads these models on the full photo score at 37.278 dB. Quality remains the recommended high-quality mode. [Calibrated native sign](../../results/cfa-joint-6000/calibrated-plaque-camera.png) · [All seven frozen photo conditions for the 32k decoder](../../results/psf-initialized-32000/photo-conditions.json)

## Same detector samples, different photographic targets

The 6,000-update continuation uses the original 33.03M decoder. For its crossed Bayer examples, it observes the same scene at each of the four physical Bayer arrangements and draws two independent photon and electronic noise realizations per pattern. A separate paired-read training task holds the latent photon counts fixed. Its 96,000 training examples also include registered camera pairs, ordinary QI photographs, optically degraded images, flats and PixelShift. The full network trained for 9,980 seconds on a Colab L4, with a peak learning rate of 0.000008. The parent and the 6,000-update EMA start with SHA256 `037b600b2847` and `4bb618a46aa9`. [Training counts, optimizer settings and duration](../../results/cfa-joint-6000/training.json) · [EMA, resumable state and source hashes](../../results/cfa-joint-6000/checkpoint.json)

The narrow model retains the 28 residual blocks, their full-width skips and a single RGB decoder. Sixteen full- and half-resolution blocks use 48 and 96 hidden channels, respectively, giving 32.29M parameters. A covariance fit on 426 examples selected existing channels and folded their contribution into the following convolution. Selection and projection took 156 seconds. After selection, 512 all-weight updates distilled the parent on 3,019 new training examples in 965 seconds on GB10. The teacher weight falls from 0.8 to 0.15. The distilled EMA starts with `ddbd2989020a`. [Selection, channel indices and narrower control](../../results/channel-student-512/fit.json) · [Distillation and trainable parameters](../../results/channel-student-512/training.json) · [EMA and archive](../../results/channel-student-512/checkpoint.json)

The calibrated plaque and fixed panels use the same full-sensor grid and source RAF, independently of the camera-processing sidecars. To render the refined radial field with the archived 6k EMA on this checkout, run the fixed-set replay below. The primary panels use blind optics and CUDA IEEE FP32. The native crop receipts record the tiled inference settings separately.

```bash
source scripts/env.sh
weights=/mnt/external/demosaic/unified-spatial-optics-20261206/cfa-joint-6000/ema-006000.safetensors
.venv/bin/python scripts/fixed_qualitative.py render --mode unified --checkpoint "$weights" \
  --ca-prior refined --label cfa-joint-6000-refined-replay
```

## Calibrated real optics and known sharp targets

All plaque comparisons use the registered 475 × 244 sensor crop at (8780, 3541), the refined radial CA field and +2 EV for the RAW. The JPEG retains its camera rendering. At row 60, geometric correction after Quality gives a 4.13 px median transition. The parent gives 3.12 px. The crossed Bayer continuation gives 2.96 px with 0.080 px median RGB midpoint separation, 1.12% maximum dark undershoot and 1.11% maximum bright overshoot. The narrow model gives 2.91 px with 0.035 px separation, 1.02% dark undershoot and zero measured bright overshoot. Neither crosses the requested half-width of 2.07 px. The metric uses six sloping edges. Fine shading within the stars is visible at native scale. [Crossed Bayer star profile](../../results/cfa-joint-6000/calibrated-star-row.png) · [Narrow decoder star profile](../../results/channel-student-512/calibrated-star-row.png)

![Registered plaque, +2 EV, showing Quality with geometric correction, the crossed Bayer decoder and the camera JPEG](../../results/cfa-joint-6000/calibrated-plaque-camera.png)

The improvement extends beyond the stars. In fixed windows on the date, gold lettering, white rim, wreath and shields, the crossed Bayer decoder recovers 23.3%, 14.0%, 10.6%, 13.9% and 23.8% more JPEG-aligned luminance detail respectively than Quality with the same geometric correction. Relative to the circular-pupil parent, the increases are smaller, 1.4–2.3%. The measurement projects a fixed spatial band onto the registered camera JPEG. Its amplitude includes the camera’s tone curve and sharpening. The calibrated 32k PSF model gives 3.64 px stars and weaker structure in those five windows than the crossed Bayer decoder. [Six native regions, source ROIs, filter and checkpoint bindings](../../results/unified-compact-readout-controls/plaque-regions.json) · [Full 32k plaque with camera JPEG](../../results/psf-initialized-32000/calibrated-plaque-camera.png)

![Plaque stars, date, lettering, rim, wreath and shield at native scale](../../results/unified-compact-readout-controls/plaque-regions.png)

We also tested two true optical targets that generate identical Bayer observations under different known point-spread functions. On 32 QI shards reserved from the circular-pupil fit, the crossed Bayer continuation gains 0.128 dB sensor PSNR on the sharp circular-pupil target versus its parent (paired 95% interval +0.041 to +0.217). The gain is 0.109 dB for a width-matched Gaussian. Its projected response to the true detail rises by 3.05 and 3.93 percentage points. The narrow decoder loses 0.720 and 0.842 dB respectively. The 6,000-update network also trained on the larger QI bank. These new acquisitions measure optical response and can share source photographs with that continuation. The narrower plaque alone would have selected the weaker photographic reconstruction. [Paired acquisition, checkpoint identities, intervals and optical simulation](../../results/unified-compact-readout-controls/optical-holdout.json)

## Where the narrow model loses color and detail

The Handorf wall first develops mottling when the hidden channels are removed, and distillation makes it stronger. Low-frequency chroma error against the exact target grows from 2.58 to 2.76 to 3.16 display codes for the parent, projected and distilled networks. Display PSNR on this crop falls from 27.52 to 26.77 to 26.46 dB. Almaty’s radial rooftop ornaments also soften. Distillation recovers some bark structure, while fur remains softer than the target. [Native coordinates, measured errors and identical display transforms](../../results/channel-student-512/channel-fit-and-distillation.json)

![Native crops before projection, after projection, after distillation and at the exact target](../../results/channel-student-512/channel-fit-and-distillation.png)

Transferring only the learned PSF modulation coefficients across the retained channels changes the f/9 width by under 0.001 px in either direction. With zero supplied blur the parent gives 3.860 px and the narrow model gives 3.746 px. Replacing the PSF coefficients leaves each zero-blur output bit-identical. Most of the narrow model’s extra sharpness comes from the other changed filters. On 72 separate acquisitions from the photographic, camera and simulated training banks, channel projection loses 0.365 dB sensor PSNR against the parent. Distillation increases the loss to 0.824 dB. [Bidirectional PSF weight exchange](../../results/unified-compact-readout-controls/optical-swap.json) · [Independent acquisitions and domains](../../results/channel-student-512/heldout.json)

## Registered native comparisons

Each exact triplet shows the same 160 × 160 Bayer observation, Quality, parent, candidate and ground truth, rendered at +3 EV. The camera comparisons use independently exposed references. The complete receipts bind source hashes, checkpoints, conditioning and display exposure. [Crossed Bayer training triplet provenance](../../results/cfa-joint-6000/fixed-triplets.json) · [Narrow decoder triplet provenance](../../results/channel-student-512/fixed-triplets.json)

![Almaty, crossed Bayer training](../../results/cfa-joint-6000/fixed-triplet-1.png)
![Handorf, crossed Bayer training](../../results/cfa-joint-6000/fixed-triplet-2.png)
![Almaty, narrow decoder](../../results/channel-student-512/fixed-triplet-1.png)
![Handorf, narrow decoder](../../results/channel-student-512/fixed-triplet-2.png)

The crossed Bayer model keeps the overcast platform sky smooth. The right cab has more visible intersections than Quality, while the lower left still loses one family of wires. Its weak nominal left diagonal scores 22.4% versus 29.0% for its parent. A measurement aligned on one green sublattice and scored on the other gives 21.7% and 28.4% respectively. The two green lattices measure 55.1% in the original single RAW, with broad conditional noise intervals. The registered station fence retains some dark pits. The +4 EV IFC helipad has identifiable trusses at ISO 700 that merge at ISO 2500. The tower edge shows faint vertical structure inside the building at ISO 700, and the open sky shows broad shading. On the other cameras, the Q2 rock glints are soft, the Sony aircraft has a clipped highlight, and the GFX 50R wall retains grain. [Native cab including camera JPEGs](../../results/cfa-joint-6000/cab.png) · [Independent green-site measurements](../../results/unified-compact-readout-controls/green-lattices/contrast.json) · [Station](../../results/cfa-joint-6000/platform.png) · [IFC, ISO 700](../../results/cfa-joint-6000/ifc-iso700.png) · [ISO 1600](../../results/cfa-joint-6000/ifc-iso1600.png) · [ISO 2500](../../results/cfa-joint-6000/ifc-iso2500.png) · [Leica, Sony and GFX 50R](../../results/cfa-joint-6000/three-cameras.png)

The overcast sky also distinguishes the decoders before display. Its native high-pass RMS in green / chroma is 1.37 / 1.19 DN16 for the parent, 1.34 / 1.17 for crossed Bayer training, 1.33 / 1.17 for the fixed rank-four transfer, and 2.43 / 1.91 for the narrow model. Quality’s deployed smooth-region fit gives 0.015 / 0.013 DN16. In the four open-sky IFC windows, crossed Bayer training reduces fine green and chroma variation relative to the parent at all three conditioning settings. This measures structure remaining in real sky. Only the separate flat and wire-ending simulations have exact clean targets. [All thirteen sky windows, band definitions and native inputs](../../results/unified-compact-readout-controls/native-sky.json)

## Which weights account for the optical improvement

Exchanging the blind lens estimator, optical encoder and decoder conditioning, and spectral optical mixing between the 6,000-update decoder and its parent moves 254,219 parameters. With the parent backbone the exchanged model gives 3.123 px stars and 29.05% weak left cab contrast, versus 3.121 px and 29.04%. With the trained backbone it gives 2.958 px and 22.40%, versus 2.958 px and 22.41%. In these photographs the star improvement and the lost cab modulation follow the changes in the remaining backbone weights. No parameters were trained in this exchange. [All four combinations, weight groups and native cab results](../../results/unified-compact-readout-controls/optics-transfer/summary.json)

## Validation photographs excluded from training

We selected 96 distinct validation photographs, checked their IDs and pixel-array hashes against the 90,778-source training split, and excluded the photographic material bank. Each source supplied one calibrated optical scene, observed twice through each of the four Bayer patterns. Across the 768 exposures, crossed Bayer training gains 0.092 dB average sensor PSNR over the circular-pupil parent (source-paired 95% interval +0.030 to +0.156). On the 32 circular-pupil scenes it gains 0.256 dB (+0.149 to +0.382). The focused subset changes by −0.045 dB (−0.166 to +0.059). Geometric correction uses the known field for Quality. The 512-source six-read SNR panel separately measures noise in ordinary photographs. [Acquisition recipe, per-domain results and model hashes](../../results/unified-compact-readout-controls/validation-bayer.json) · [Every validation exposure group](../../results/unified-compact-readout-controls/validation-bayer-rows.json.gz)

Across the 96 photographs the 0.092 dB sensor improvement comprises 0.045 dB from errors that depend on Bayer pattern, 0.029 dB from independent detector noise, and 0.018 dB from bias common to all patterns. Each photograph contributes equally. On focused scenes the pattern and noise terms still improve, by 0.035 and 0.040 dB, while common bias costs 0.120 dB. Across all three optical conditions, the gain over geometrically corrected Quality is 1.965 dB in sensor space and 1.387 dB after rendering. Repeat noise accounts for a 0.127 dB disadvantage in the sensor-space comparison with Quality. The decomposition uses independent-repeat cross products and partitions each source’s log error ratio before averaging. [Per-component intervals for focused, circular-pupil and Gaussian cases](../../results/unified-compact-readout-controls/crossed-error-attribution.json)

On 96 controlled crossings, crossed Bayer training reduces the mean signed transfer beyond the strand ending by 1.95 percentage points versus its parent (95% interval −2.34 to −1.54). The 95th percentile of absolute transfer falls from 20.76% to 14.83%, still above Quality’s 4.53%. The narrow model measures 16.5% and shows streaks on otherwise flat surfaces. Its mean high-pass green/chroma residuals rise to 13.00/8.80 DN16, versus 3.92/3.91 with crossed Bayer training and 3.91/3.75 for Quality. [Source-paired intervals](../../results/unified-compact-readout-controls/paired-controls.json) · [Flat-field residuals](../../results/unified-compact-readout-controls/flat.png) · [Wire endings on different backgrounds](../../results/unified-compact-readout-controls/boundary.png)

A separate scene-linear highlight test at 1×, 2.5× and 6× exposure gives crossed Bayer training +0.429, +0.113 and +0.127 dB rendered PSNR against Quality. The narrow model loses 2.433, 2.661 and 2.382 dB. [Unclipped radiance, colors and highlight headroom](../../results/unified-compact-readout-controls/highlight.json)

## Compressing the trained backbone change

Each large trained convolution was expressed as its parent value plus the leading four singular components of the change. Small tensors transfer directly. The result folds into one ordinary 33.03M network with the same operations as the parent. The compact representation uses 738,338 values and occupies 2,447,548 bytes. Reconstructing the standalone FP16 weights from these factors reproduces every parameter exactly. No further training was needed. The merged SHA256 starts with `3db13956aca2`. [Projection by layer](../../results/unified-compact-readout-controls/optics-transfer/rank-spectrum.json) · [Factor archive and verification](../../results/unified-compact-readout-controls/optics-transfer/factor-archive.json) · [Runnable merged checkpoint](../../results/cfa-rank4-static/checkpoint.json)

On another 56 photographs excluded from training and the preceding 96-source test, the fixed rank-four transfer gains 0.132 dB sensor PSNR on the optically soft targets and 0.110 dB on the sharp targets. Forcing the change to zero at zero supplied blur and increasing it with the known loss of optical contrast at sensor Nyquist gives an exactly zero soft-target difference and +0.044 dB on sharp targets (−0.001 to +0.094). On DSCF3689 this aperture-conditioned version gives 3.085 px stars, compared with 3.121 px for the parent. It retains 28.8% on the nominal cab’s weak left diagonal. The constant rank-four result is evaluated separately. [Validation sources, confidence intervals and treatment of the known blur](../../results/unified-compact-readout-controls/optics-transfer/rank-validation.json) · [Aperture-conditioned stars](../../results/unified-compact-readout-controls/optics-transfer/aperture-plaque.json) · [Aperture-conditioned cab](../../results/unified-compact-readout-controls/optics-transfer/aperture-cab.json)

Both optical studies are disjoint from training and from each other by source-pixel hash. Some source photos also appear as different acquisitions on the canonical 427-photo or 512-photo panels. Excluding all such photos leaves 60 independent sources for crossed Bayer training and 34 for rank-four transfer. The crossed Bayer improvement is still +0.089 dB sensor PSNR (paired 95% interval +0.006 to +0.171). The rank-four estimates are +0.130 dB on soft targets and +0.122 dB on sharp targets, with both smaller-sample intervals crossing zero. [Source intersections and sensitivity to the choice of validation photos](../../results/unified-compact-readout-controls/validation-source-independence.json)

The aperture-conditioned native replay changes the stars slightly and leaves the faint left cab diagonal visually close to its parent. [Native parent and aperture-conditioned sign, cab and exact targets](../../results/unified-compact-readout-controls/optics-transfer/aperture-native.png)

The fixed rank-four model resolves the calibrated stars at 3.079 px with 0.092 px RGB midpoint spread. At nominal ISO 6400, cab contrast is 40.0% / 23.8% on the left and 49.1% / 43.0% on the right. The registered platform sky stays smooth. Dark points persist inside the fence, and roof ornament and fur remain soft. The western IFC sky shows broad shading, and its truss weakens as the conditioning rises to ISO 2500. The additional camera review shows smooth shadows in the Q2 crop, a clipped Sony fuselage and visible grain in the GFX 50R wall. [Calibrated plaque and camera JPEG](../../results/cfa-rank4-static/calibrated-plaque-camera.png) · [Both cab crops and both noise profiles](../../results/cfa-rank4-static/cab.png) · [Station, foliage and fence](../../results/cfa-rank4-static/platform.png) · [IFC at +4 EV](../../results/cfa-rank4-static/ifc-iso700.png) · [Other cameras](../../results/cfa-rank4-static/three-cameras.png)

On the controlled wire crossings, rank-four transfer recovers 87.2% of the intact wire modulation versus 48.0% for Quality. At 6–12 pixels beyond the true ending its 95th-percentile absolute transfer is 14.90% versus 4.53%. With no continuing cross wire those figures are 11.77% and 5.63%. In the native examples the stronger response inside the mesh and the false extension into neighboring texture are both visible. The 96 uniform and gently sloping synthetic fields average 3.96 / 3.99 DN16 high-pass green / chroma. The rank-four model gains 0.484 / 0.129 / 0.222 dB rendered PSNR on independent physical highlights at 1× / 2.5× / 6×. Colored-highlight error increases slightly at 2.5×. [Interrupted crossings](../../results/cfa-rank4-static/crossing.png) · [Independent backgrounds](../../results/cfa-rank4-static/boundary.png) · [Flat fields](../../results/cfa-rank4-static/flat.json) · [Highlight errors](../../results/cfa-rank4-static/headroom.json)

On the 512-photo panel with six independent reads per noise level, the rank-four projection increases repeat-only SNR over the full 6k model by 0.221 / 0.113 / 0.051 dB. All three paired 95% intervals are positive. Its mean repeat-only differences from Quality are −0.002 / −0.026 / −0.061 dB, with every interval including zero. Its total physical radiance SNR changes by +0.211 / +0.134 / +0.076 dB against Quality. Only the low-noise total interval excludes zero. The matched full 6k model has better mean total SNR at all three levels. [Same-device, same-observation comparisons](../../results/unified-compact-readout-controls/repeat-rank-comparison.json) · [Per-source differences against Quality](../../results/cfa-rank4-static/target-domains.json)

![Fixed rank-four transfer, native Almaty, +3 EV, noisy to exact photographic target](../../results/cfa-rank4-static/fixed-triplet-1.png)
![Fixed rank-four transfer, native Handorf, +3 EV, noisy to exact photographic target](../../results/cfa-rank4-static/fixed-triplet-2.png)

## Full-resolution runtime on GB10

Each candidate used its own validated 1024-pixel TensorRT trunk for the 102 MP DSCF3842 RAW and the native plaque crop. The CLI measured end-to-end seconds including RAW development and TIFF output. Each row gives two trials per model in a bracket with Quality and the circular-pupil decoder. The ROI timings include a substantial cold-start spread. Repeated output TIFFs within every policy matched byte-for-byte.

| Candidate | Full RAW, Quality | Full RAW, circular-pupil | Full RAW, candidate | Plaque, Quality | Plaque, candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| [32k PSF decoder](../../results/psf-initialized-32000/runtime/summary.json) | 30.6 / 30.4 | 36.8 / 36.7 | 34.1 / 34.0 | 6.9 / 5.3 | 6.8 / 3.2 |
| [Four Bayer patterns](../../results/cfa-joint-6000/runtime/summary.json) | 33.5 / 30.8 | 41.4 / 36.8 | 40.1 / 39.6 | 16.2 / 4.9 | 8.5 / 5.7 |
| [Rank-four transfer](../../results/cfa-rank4-static/runtime/summary.json) | 30.1 / 30.4 | 36.9 / 37.0 | 38.9 / 39.0 | 16.7 / 5.5 | 9.0 / 8.2 |
| [Narrow decoder](../../results/channel-student-512/runtime/summary.json) | 30.3 / 30.3 | 36.8 / 36.9 | 35.5 / 35.1 | 4.1 / 4.0 | 3.1 / 3.0 |

The narrow decoder saves under two seconds against its parent on the full RAW in its bracket. It still takes longer than Quality and has the largest photographic PSNR loss. The fixed rank-four update changes only the values of existing parameters. [Tile sizes and native differences](optical-response.md#skipping-empty-directional-spectra-on-the-gb10)

## Full photographic, camera and repeat-noise panels

All photo differences average paired results over the same 427 source images and all four Bayer patterns. The six-noisy column omits the ADC-only observation. The known and unseen camera columns use the frozen 72 and 90 measurements. In the two SNR columns that use physical radiance, total error includes bias and repeat noise, and repeat-only SNR measures variation over six independent exposures. Each triplet gives the differences from Quality at low, middle and high noise in dB. The historical total SNR uses the reference-white target. The photo and camera observations and the SNR panel use blind optics. The plaque scores use the calibrated f/9 diffraction width and refined radial CA.

Relative to the circular-pupil training parent, all-photo PSNR changes by −0.015 dB for four-pattern training, −0.021 dB for its rank-four projection, and −1.632 dB for the narrow student. On the five unseen camera scenes, four-pattern training trails Quality on all five. The largest gaps are 0.484 dB on Coulicoco and 0.397 dB on the Expedit shelf. The rank-four model recovers two of those five scene wins. [Full continuation against the matched parent](../../results/cfa-joint-6000/matched-sensor-training.json) · [Rank-four transfer](../../results/cfa-rank4-static/matched-sensor-training.json) · [Narrow student](../../results/channel-student-512/matched-sensor-training.json) · [Native and numerical source verification](../../results/unified-compact-readout-controls/review.json)

| Model | All 427, dB | Difference from Quality [paired 95% interval] | Six noisy conditions, difference | Known / unseen camera PSNR |
| --- | ---: | --- | ---: | --- |
| Quality | 37.247 | Reference | Reference | 54.337 / 53.978 |
| [Circular-pupil parent](../../results/circular-pupil-576/paired-primary.json) | 37.268 | +0.020 [+0.009, +0.031] | −0.021 | 54.295 / 53.893 |
| [Narrow decoder](../../results/channel-student-512/paired-primary.json) | 35.636 | −1.612 [−1.663, −1.562] | −1.402 | 53.930 / 53.688 |
| [Crossed Bayer training](../../results/cfa-joint-6000/paired-primary.json) | 37.252 | +0.005 [−0.006, +0.016] | −0.038 | 54.244 / 53.743 |
| [Fixed rank-four backbone](../../results/cfa-rank4-static/paired-primary.json) | 37.247 | −0.001 [−0.012, +0.010] | −0.042 | 54.191 / 53.873 |

| Model | Nominal left | Nominal right | Station-fit left | Station-fit right |
| --- | ---: | ---: | ---: | ---: |
| Quality | 6.0 / 7.6% | 18.8 / 12.4% | 15.0 / 16.6% | 24.3 / 19.9% |
| [Circular-pupil parent](../../results/circular-pupil-576/cab.png) | 49.6 / 29.0% | 58.8 / 49.8% | 46.7 / 37.5% | 56.4 / 48.9% |
| [Narrow decoder](../../results/channel-student-512/cab.png) | 46.7 / 21.3% | 55.1 / 38.6% | 42.0 / 24.6% | 50.0 / 37.1% |
| [Crossed Bayer training](../../results/cfa-joint-6000/cab.png) | 37.9 / 22.4% | 45.3 / 39.5% | 40.5 / 36.1% | 52.8 / 47.3% |
| [Fixed rank-four backbone](../../results/cfa-rank4-static/cab.png) | 40.0 / 23.8% | 49.1 / 43.0% | 40.8 / 36.4% | 52.6 / 46.7% |

| Model | Historical total SNR | Sensor radiance total SNR | Sensor radiance repeat-only SNR |
| --- | --- | --- | --- |
| [Circular-pupil parent](../../results/circular-pupil-576/target-domains.json) | −0.198 / −0.253 / −0.247 | +0.330 / +0.207 / +0.158 | −0.248 / −0.251 / −0.260 |
| [Narrow decoder](../../results/channel-student-512/target-domains.json) | −2.183 / −1.459 / −0.872 | −2.181 / −1.505 / −0.893 | +2.004 / +0.165 / −0.582 |
| [Crossed Bayer training](../../results/cfa-joint-6000/target-domains.json) | −0.253 / −0.281 / −0.273 | +0.293 / +0.165 / +0.122 | −0.223 / −0.139 / −0.112 |
| [Fixed rank-four backbone](../../results/cfa-rank4-static/target-domains.json) | −0.303 / −0.324 / −0.313 | +0.211 / +0.134 / +0.076 | −0.002 / −0.026 / −0.061 |

| Model | Star width, px | RGB midpoint spread, px | Dark undershoot | Bright overshoot | Direction reversal |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Circular-pupil parent](../../results/circular-pupil-576/calibrated-plaque-camera.json) | 3.121 | 0.100 | 1.32% | 1.48% | 0.00% |
| [Narrow decoder](../../results/channel-student-512/calibrated-plaque-camera.json) | 2.907 | 0.035 | 1.02% | 0.00% | 0.00% |
| [Crossed Bayer training](../../results/cfa-joint-6000/calibrated-plaque-camera.json) | 2.958 | 0.080 | 1.12% | 1.11% | 0.00% |
| [Fixed rank-four backbone](../../results/cfa-rank4-static/calibrated-plaque-camera.json) | 3.079 | 0.092 | 1.27% | 1.44% | 0.00% |

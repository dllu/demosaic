# A DRUNet-scale joint Bayer restoration network

This study predates the bundled sensor-frame DRUNet and the Stage 2 NAFNet. [Compare those models on the same scenes](../unified-stage2/README.md).

Unified Physics restores camera-linear RGB from one Bayer exposure. Its 32,951,623 trainable parameters include a 32,640,960-parameter full-resolution DRUNet backbone. A single learned RGB output jointly handles interpolation, denoising and optical correction. The teacher networks run during training. The exported model loads its own weights. [Network](../../../src/demosaic/unified_gat.py) · [Inference](../../../src/demosaic/unified_inference.py) · [Earlier 2.5M study](../unified-gat/README.md)

The [33.03M sensor-frame successor](../unified-frame/README.md) reuses the wide-context backbone and Bayer lens estimator, adds a shared native input stem and self-attention, and replaces the per-tile affine scaling.

## How the sensor enters the network

An invertible, white-normalized signed generalized Anscombe transform (GAT) preserves below-black measurements and above-white predictions. On each tile a lens encoder estimates a smooth, spatially varying red/blue displacement field and RGB blur. A supplied camera calibration sets the starting position for each color at each site. The network predicts a bounded adjustment to it. With a missing calibration the lens encoder estimates the field from the Bayer data. Aperture and known pixel pitch give an optional diffraction-based blur prior. This is an approximation to the PSF of the lens at the scene depth. The model can also accept three explicit blur sigmas in sensor pixels. [Lens calibration](../../../src/demosaic/optical_calibration.py)

The original four signed phase measurements, their four detector saturation bits, aligned phases, Bayer layout, shot/read noise and optics enter a learned input projection. The native RGB skip carries a Malvar interpolation of the aligned signed observations at full sensor resolution. The network adds one learned residual to that image. There is no DC averaging window in the skip. A reversible per-tile affine change of coordinates matches the dynamic range used by the pretrained trunk. The signed-GAT inverse returns sensor radiance. [Native skip, phase, saturation and round-trip tests](../../../tests/test_unified_gat.py)

## Warm start and supervision

The native training pool contains 90,778 QI photographs, 18,156 procedural sources and 4,096 measured crops from 32 admitted paired-RAW scenes. The registered train, plaque, IFC captures and their siblings are excluded. Optically augmented examples apply radial CA in linear light before pixel integration and Bayer/noise sampling. Gaussian and field-dependent PSFs vary across examples. Targets retain finite pixel integration while removing up to 0.45 pixel of simulated Gaussian floor. Measured-pair loss uses the supplied supervision mask.

Quality supplied 32,639,232 pretrained DRUNet parameters. Training-only outputs from Quality and Optical Joint provided 512 additional teaching observations. A regularized fit matches the input feature projection and single RGB residual projection, with independent fit, tuning and withheld subsets of the teaching examples. On withheld native teaching crops, the fitted student measured 36.33 dB against clean targets, the native interpolation 31.40 dB and the teacher 39.78 dB. All 75 parameter tensors changed during the first full run. The bottleneck weights moved by 8.0% of their initial L2 norm. The calibrated continuation changed all 75 tensors again. [Weight changes by encoder and decoder stage](../../results/unified-physics-v2/trainable-update.json) Teacher minibatches occur on every fourth update in the first half, with decaying weight. The second half uses ground truth alone. [Initialization](../../results/unified-physics-v2/teacher-initialization.json) · [Teaching observations](../../results/unified-physics-v2/teacher-observations.json) · [Warm-start diagnostic](../../results/unified-physics-v2/controls/warm-diagnostic.json)

The objective combines signed-GAT and rendered-color error, spatial detail, independent exact-target slopes, known optical geometry and matched wire interventions. At a saturated detector site, the projected prediction is reblurred, re-mosaiced and scored by a right-tail likelihood. The implementation uses a Gaussian approximation to Poisson–Gaussian noise at white, a one-sided quadratic in the noise-free limit and a half-code threshold assuming a 16-bit ADC. The wide-context continuation uses the actual 12-, 14- or 16-bit top-bin edge after black-level normalization for the mixed-ADC optical exposures. This preserves a lower bound on the irradiance of the clipped site. Multiple completely clipped channels can still leave the true highlight radiance undetermined. [Frozen training sources](../../results/unified-physics-v2/training-source.tar.gz)

The normal training entry verifies the donor and teaching-observation hashes, fits both projections and saves an initialization receipt. After preparing the admitted source banks and measured pairs, the initial and subsequent schedules use these commands. The checkpoint paths in the last command refer to the full optimizer state and matching FP32 EMA of the calibrated parent.

```bash
.venv/bin/python scripts/prepare_unified_distillation.py .cache/unified-physics-v2/teachers --batches 128
.venv/bin/python scripts/train_unified_gat.py RUN --donor QUALITY.safetensors \
  --banks .cache/unified-gat-v1/compact-bank0 .cache/unified-gat-v1/compact-bank2 \
  --native-bank .cache/unified-gat-v1/native96 --compact --steps 24000 --batch-size 8
.venv/bin/python scripts/train_unified_calibration.py RUN_GEOMETRY PARENT_RESUME.pt PARENT_EMA.safetensors \
  --banks .cache/unified-gat-v1/compact-bank0 .cache/unified-gat-v1/compact-bank2 \
  --native-bank .cache/unified-gat-v1/native96 --compact --long-context --measured-geometry --steps 12000 --batch 8
```

The first recorded run used different local and Colab batch sizes across its handoff. Use its per-stage receipts for the exact historical budget. [QI bank preparation](../../../scripts/prepare_unified_native_bank.py) · [Compact bank verification](../../../scripts/prepare_unified_cloud_bank.py) · [Measured RAW admission](../../../scripts/prepare_unified_pairs.py)

## Compute and checkpoints

A matched restoration training-step benchmark at 96×96 and batch eight measured 238 examples/s on GB10 and 218 examples/s on the Colab L4. These measurements omit input preparation. The first 4,000 training updates ran on the GB10. The L4 continued from a hash-verified raw, EMA and Adam state. Its 96×96 native bank retained one crop for each of the 90,778 photographs and 18,156 procedural sources. The larger 180×180 and 300×300 banks used 6,830 and 2,559 training photographs plus 1,362 and 513 procedural sources, respectively. [GB10](../../results/unified-physics-v2/gb10-benchmark.json) · [L4](../../results/unified-physics-v2/l4-benchmark.json) · [Handoff](../../results/unified-physics-v2/colab-handoff.json)

## Registered comparisons

The Ochanomizu cab uses fixed 160×160 left and right crops, both noise profiles, the two camera JPEGs and an independently exposed f/5.6 ISO 100 reference. Mesh contrast is signed and registered independently from the model output. The platform comparisons include foliage, coarse chain link, building detail and overcast sky. IFC uses +4 EV and conditioning ISO 700, 1600 and 2500. The Union Pacific plaque uses the embedded lens information and matched camera JPEG. Star profiles are measured on camera-linear data. Surface shading, date lettering, the light border and the wreath are part of the native review. These capture families and their siblings are excluded from training. Repeated visual feedback on them guided experiment selection. [Crop geometry and source bindings](../../../configs/fixed-qualitative.json)

## Native images with exact targets

These two held-out QI photographs have simulated Bayer observations and exact integrated camera-RGB targets. Each panel shows the same 96×96 native pixels. The first column displays the noisy exposure with Malvar interpolation. Every column uses the same white balance, color matrix, sRGB transfer and 0 EV. The geometric Quality comparison uses the same calibration as the unified model. [Source coordinates, noise coefficients and checkpoint hashes](../../results/unified-physics-v2/triplets.json)

![First native noisy Bayer, geometric Quality, unified restoration and exact target](../../results/unified-physics-v2/target-1.png)
![Second native noisy Bayer, geometric Quality, unified restoration and exact target](../../results/unified-physics-v2/target-2.png)

## Material and calibration controls

The finite-material branch starts at the same 4,000-update optimizer state. It received 4,000 additional updates on the GB10, totaling 23,000 additional examples in 748 seconds. Independently drawn foreground reflectance and physical opacity model two wire families sharing an intersection. Finite masks cover parts of a photographic backdrop. The paired observations share a lens and the common part of their Poisson–Gaussian noise. A localized frequency loss uses the known inserted material and its exact antialiased target. On the cab, stronger coherent contrast is accompanied by colored grain and missing crossings. Overcast platform sky and IFC sky acquire plainly visible chromatic texture at native exposure. The façade shows spurious patterns across its brickwork. [Training](../../results/unified-physics-materials-v2/training.json) · [Cab and independent reference](../../results/unified-physics-materials-v2/cab.png) · [IFC at ISO 1600](../../results/unified-physics-materials-v2/ifc-iso1600.png) · [More exact native crops](../../results/unified-physics-materials-v2/exact-targets.png)

At the first model’s 8,000-update checkpoint, a sharp 256-pixel nominal ISO 100 batch produced an average estimated PSF sigma of 1.17 pixels. Supplying the true zero blur recovered several dB on diagnostic subsets. Supplying a zero color displacement alone did little. Moving the grid across tile sizes 128–512 also failed to recover the left cab mesh. On the calibrated 6,000-update diagnostic, revealing the true zero blur improves the nominal ISO 100 subset by 0.23 dB. The earlier several-dB failure is much smaller. [Source-bound comparison](../../results/unified-physics-v2/controls/calibrated-interim-priors.json)

The continuation uses the same network and strengthens optical supervision with a larger surrounding Bayer field. It compares registered predictions when known native optics are supplied and withheld. The input projection’s four subpixel kernels share their spatial sum for each input channel. This training constraint folds into the ordinary convolution weights and adds zero operations at export. Independent sparse detector defects augment the training observations. [Optical-cue controls](../../results/unified-physics-v2/controls/physics-cue-ablation.json) · [Tile-size control](../../results/unified-physics-v2/controls/context-test.json) · [Continuation recipe](../../../scripts/train_unified_calibration.py)

The shared 4,000-update parent scored 33.188 / 52.973 / 52.092 dB on the full photo / known / unseen panels. The normalized continuation lost 3.160 dB on the photo panel. Materials gained 0.144 dB there and lost 3.811 / 4.183 dB on the camera panels. Both the lens-calibration continuation and the wide-context continuation inherit the full trainable parameters and optimizer. The calibrated endpoint comprises 2,500 accepted L4 updates and 9,500 GB10 updates. Colab reclaimed the L4 after update 9,000. The recovered trajectory contributed 92,000 examples in 23.4 training minutes. [Shared parent](../../results/unified-physics-v2/controls/prefix-004000/prefix.json) · [Normalized paired comparison](../../results/unified-physics-v2/paired-ancestry.json) · [Materials paired comparison](../../results/unified-physics-materials-v2/paired-ancestry.json) · [Recovery and log hashes](../../results/unified-physics-calibrated-v3/recovery.json)

The wide-context run distills fresh teacher predictions on training photographs and finite photographic wire materials. Its generated wire fields span 256–384 native pixels. Surface colors come from shared shading, independently drawn reflectances and photographic foreground colors. Matched blank fields and a local white-balanced opponent-color loss penalize invented texture. The sharper target keeps pixel integration and removes the simulated Gaussian floor of at most 0.45 pixel. The underlying QI raster retains any blur present in its source photograph. [Training recipe](../../../scripts/unified_wide_training.py) · [Frozen source](../../results/unified-physics-wide-v4/training-source.tar.gz)

The calibrated model gives the platform fence two continuous diagonals in the central crop. On the darker cab it still loses intersections, especially on the left. The gray-green painted surface picks up green and magenta bands. On Handorf, broader timber and brick edges look sharper, but mottling covers mortar and flat timber. The Almaty rooftop loses small ornament visible in the exact target. Fine fur and bark remain recognizable. At all three IFC priors, colored grain obscures dark helipad markings and low-amplitude streaks remain in the sky. At the plaque, gold letter edges, white rim and shield numerals sharpen alongside the stars. Foliage around the wreath remains less distinct than the main lettering. The camera JPEG has deeper blacks and a different local contrast curve. [Plaque](../../results/unified-physics-calibrated-v3/plaque.png) · [Both cab frames and JPEGs](../../results/unified-physics-calibrated-v3/cab.png) · [Exact targets](../../results/unified-physics-calibrated-v3/exact-targets.png) · [IFC at ISO 1600](../../results/unified-physics-calibrated-v3/ifc-iso1600.png)

In the additional Q2, Sony and GFX50R captures, the blue/yellow edge tint on the Q2 rock is reduced. The Sony windows and fuselage seam become more distinct, with a colored outline near some bright window edges. Most aggregate texture on the GFX50R concrete stays close to the photographic baseline. These camera captures provide qualitative comparisons without an exact reference. [Three-camera crops](../../results/unified-physics-calibrated-v3/three-cameras.png)

The 16,000-update wide-context branch saw 128,000 restoration examples on the A100 in 33.8 minutes. It changed all 75 parameter tensors. The platform sky has visibly less mottling than the calibrated parent and the two platform fence directions remain continuous. The right cab crop follows both diagonals more clearly than Quality. Frequent left-hand crossings disappear, and the central wire on the right looks weaker than the ISO 100 reference. The Handorf brickwork recovers sharper mortar with fewer false patterns than the material-only branch. Fine Almaty rooftop decoration and the sunflower seed texture still soften. The plaque renders the date, gold strokes and rim distinctly with modest tonal variation on each star. At IFC, fine grain remains on the helipad and the area adjoining the tower. [Native multi-checkpoint comparison](../../results/unified-physics-wide-v4/native-lineage.png) · [Source coordinates and noise](../../results/unified-physics-wide-v4/native-lineage.json) · [Plaque and JPEG](../../results/unified-physics-wide-v4/plaque.png) · [Measured training and source hashes](../../results/unified-physics-wide-v4/compute.json)

On the three additional cameras, wide-context training reduces the blue/yellow Q2 rock edge, keeps the Sony window edges softer than the calibrated parent and retains most of the GFX50R concrete aggregate. On amplified flat-field residuals a fine pattern is visible. The matched single-wire insertion also leaves a faint continuation where the surface ends. [Three cameras](../../results/unified-physics-wide-v4/three-cameras.png) · [Amplified exact-flat residuals](../../results/unified-physics-wide-v4/flat-nulls.png) · [Finite wire against a different material](../../results/unified-physics-wide-v4/boundary-leakage.png)

## Blind lens measurements

The calibrated encoder receives known displacements before demosaicing and can preserve a supplied radial field to a fraction of a pixel. The learned blind field in the first three models averages near zero. On 96 validation photographs, its red and blue errors are 0.771 and 0.863 pixel, versus 0.766 and 0.861 for a constant zero field. An isolated fit on 80,000 paired lens observations reduced blur sigma error from 0.436 to 0.347 pixel. It left the blind CA errors at 0.769 and 0.864 pixel. Its optical-panel score fell 0.24 dB and colored texture remained visible on painted metal and IFC sky. [Paired lens experiment and native targets](../../results/unified-lens-pairs-v1/README.md)

The measured-geometry branch uses local green measurements to estimate motion before the encoder. At each red/blue site, its guide averages the four immediate green neighbors. Locally normalized red/green and blue/green residuals and spatial derivatives give two small least-squares systems. Gradient energy, noise and channel agreement regulate how much motion they supply. The existing lens encoder sees these measurements when calibration is absent and learns to adjust them. With a supplied calibration the encoder uses that field. This adds no trainable parameters. [Sensor-grid computation](../../../src/demosaic/bayer_geometry.py) · [Layout, sign and flat-field tests](../../../tests/test_unified_gat.py)

A frozen-weight control isolates the effect of the new input. Across 96 held-out fields, red/blue displacement errors fell from 0.771/0.863 to 0.508/0.600 pixel. On another 96 photographs with exactly zero CA, the control introduced 0.150/0.158 pixel of false motion and lost 0.54 dB against supplying the known zero field. Genuine color boundaries are a source of ambiguity. The end-to-end geometry branch starts from the calibrated parent, uses known-zero and nonzero fields during training, and learns from paired optical acquisitions and fresh training-only teachers. The wide-context and measured-geometry branches share an ancestor. [Calibration and exact-zero controls](../../results/unified-physics-geometry-v5/controls/README.md)

The 12,000-update end-to-end geometry run reduced blind red/blue displacement error to 0.506/0.601 pixel on the 96 mixed-field exposures. On the known zero-CA controls it introduced 0.146/0.152 pixel of false motion. Its photo performance was 35.540 dB. At +2 EV on the plaque, the white border, star shading, date, both shields and gold lettering read distinctly. At +4 EV on the nominal-ISO cab, the left crop lost many crossings and the right crop retained one stronger diagonal. The tinted painted surface remained grainier than Quality. The IFC helipad had a fine but visibly noisy rim, colored grain toward its lights, and a faint straight brightness boundary through its dark surface. The exact sunflower target retains more tiny seeds than the output, while the window crop recovers the individually separated frames. On the Q2 the upper rock stays soft. Sony windows have visibly distinct outlines and most of the GFX50R wall texture remains. [Displacement and zero-field error](../../results/unified-physics-geometry-v5/paired-geometry.json) · [Plaque](../../results/unified-physics-geometry-v5/plaque.png) · [Both cab crops](../../results/unified-physics-geometry-v5/cab.png) · [Helipad](../../results/unified-physics-geometry-v5/ifc-iso700.png) · [Three-camera replay](../../results/unified-physics-geometry-v5/three-cameras.png)

## Independent sensor exposures during training

A paired wire-present and wire-absent example holds the lens, background and common photons fixed. Differencing the two reconstructions isolates the wire response, but cancels any residual error common to both. A third continuation starts at the calibrated checkpoint with the same Bayer registration and full RGB decoder as the measured-geometry model. It generates two independent sensor exposures of each intervention and retains the exact integrated radiance. The loss measures repeat variance, local mean bias and the phase-sensitive error in the finite wire’s contrast. It also scores independent exposures of ordinary photographs and flat fields. The reversible normalization span varies during these training draws. The native skip and its inverse still use the same span. All of these changes apply during training. [Repeat draws and objective](../../../scripts/unified_repeat_training.py) · [Frozen training source](../../results/unified-physics-repeats-v6/training-source.tar.gz)

The two physical-calibration continuations use the same training banks and calibrated parent. They differ in draw composition, normalization augmentation and update budget, so their endpoint differences include all three changes. For the 18,000-update independent-repeat run, add `--repeat-supervision` to the measured-geometry command above and set `--steps 18000`.

The geometric model’s full-camera ablation gives 2.78 pixels across the plaque stars with the embedded prior and 3.09 pixels with the prior withheld. The two crops look similar on the gold strokes and star relief. The camera JPEG has considerably darker blacks and a more pronounced texture on the wreath. The full 102 MP CLI averaged 30.32 s with the prior, 30.38 s blind, and 34.02 s for matched Quality. [Native blind and embedded plaque](../../results/unified-physics-geometry-v5/plaque-prior-ablation.png) · [RGB profiles](../../results/unified-physics-geometry-v5/plaque-prior-ablation.json) · [Independent export receipts](../../results/unified-physics-geometry-v5/timings.json)

The sensor-repeat control completed 18,000 updates and 144,000 restoration examples in 46.3 minutes. Its two nominal right-hand cab directions recover 49.4% and 49.1% of the ISO 100 reference. Both left-hand directions are below 19%. The independent SNR differences against Quality are −2.15, −1.33 and −0.87 dB at low, middle and high noise. The right-hand diagonals are visible but portions have green and magenta shading. Crossings in the left crop fade into the painted cab. Platform fence diamonds survive and distant open sky looks smooth. A vertical discontinuity crosses the faint helipad rim at each IFC conditioning level. On the exact targets, doors and window frames are more distinct while the brick mortar, sunflower center and rooftop ornament lose fine detail. The plaque retains the date and shield outlines with a median star width of 2.61 px and RGB midpoint spread of 0.07 px. [Native lineage including both cab regions](../../results/unified-physics-repeats-v6/native-lineage.png) · [Helipad at ISO 1600](../../results/unified-physics-repeats-v6/ifc-iso1600.png) · [Plaque and camera JPEG](../../results/unified-physics-repeats-v6/plaque.png) · [Training and host receipts](../../results/unified-physics-repeats-v6/compute.json)

Fine alternating grain appears on independently simulated flat surfaces in the sensor-repeat control. Some photographic materials retain wire texture closer to the boundary than Quality. The Q2 rock edges lose some blue/yellow tint, the Sony window outlines become sharper, and the GFX50R concrete panels keep broadly similar aggregate texture. [Flat-field controls](../../results/unified-physics-repeats-v6/flat-nulls.png) · [Paired photographic leakage examples](../../results/unified-physics-repeats-v6/photographic-leakage.png) · [Six cross-camera crops](../../results/unified-physics-repeats-v6/three-cameras.png)

The sensor-repeat model’s blind and embedded plaque exports have median widths of 2.78 and 2.61 pixels, respectively. Both retain a gray gradient on the stars and sharper gold lettering than geometric Quality. End-to-end CLI times averaged 30.20 s for the full train frame and 2.99 s for the plaque crop with embedded calibration. Quality averaged 31.09 s and 4.60 s in the same interleaved runs. [Embedded and blind native crops](../../results/unified-physics-repeats-v6/plaque-prior-ablation.png) · [Profile comparisons](../../results/unified-physics-repeats-v6/plaque-prior-ablation.json) · [Native target 1](../../results/unified-physics-repeats-v6/target-1.png) · [Native target 2](../../results/unified-physics-repeats-v6/target-2.png) · [Coordinates, exposures and checksums](../../results/unified-physics-repeats-v6/triplets.json)

## Measured endpoints

The 427-photo panel balances seven input conditions and four Bayer patterns for each photograph. The known and unseen camera panels use measured CFA sites across four and five scenes. All checkpoint comparisons use the same 3,162 input batches. The 128-photo optical test uses new simulated fields on validation images and supplies a noisy lens calibration. In that test Quality with cubic geometric correction scores 35.53 dB. [Comparable historical scores](../../performance-history.md)

| Model | 427 photo / known / unseen (dB) | 128 optical photos (linear dB) | Total SNR Δ vs Quality, low / middle / high (dB) |
|---|---|---|---|
| Quality | 37.247 / 54.337 / 53.978 | 34.55 | Reference |
| [Direct CA](../../results/direct-ca-v1/primary.json) | 33.292 / 52.774 / 51.813 | [39.57](../../results/direct-ca-v1/optical.json) | [-3.57 / -2.43 / -1.75](../../results/unified-physics-repeats-v6/controls/ca-direct-v1-snr.json) |
| [Released Spectral CA](../../results/spectral-ca-measured-v1/primary.json) | 37.094 / 54.194 / 53.767 | [36.33](../../results/spectral-ca-measured-v1/optical.json) | [-0.08 / -0.02 / -0.08](../../results/unified-physics-repeats-v6/controls/spectral-ca-measured-snr.json) |
| [Optical Joint](../../results/ca-optical-joint-v1/primary.json) | 37.245 / 54.336 / 53.909 | [36.98](../../results/ca-optical-joint-v1/optical.json) | [0.17 / 0.18 / 0.17](../../results/ca-optical-joint-v1/confirm-snr-a100.json) |
| [Normalized](../../results/unified-physics-v2/paired-primary.json) | 30.027 / 49.632 / 50.966 | 36.14 | -2.94 / -2.22 / -1.75 |
| [Physical materials](../../results/unified-physics-materials-v2/paired-primary.json) | 33.332 / 49.161 / 47.910 | 35.50 | -4.06 / -2.92 / -2.31 |
| [Calibrated](../../results/unified-physics-calibrated-v3/paired-primary.json) | 35.596 / 53.141 / 51.889 | 36.34 | -2.11 / -1.43 / -1.05 |
| [Wide-context](../../results/unified-physics-wide-v4/paired-primary.json) | 36.111 / 53.702 / 52.960 | 36.51 | -1.43 / -0.97 / -0.75 |
| [Measured geometry](../../results/unified-physics-geometry-v5/paired-primary.json) | 35.540 / 53.908 / 53.256 | 36.59 | -2.02 / -1.26 / -0.80 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/paired-primary.json) | 35.518 / 53.737 / 53.492 | 36.58 | -2.15 / -1.33 / -0.87 |

The independent SNR test starts from 512 further sources and draws six sensor realizations at each noise level. Total SNR includes bias and repeat noise. The intervals below are source-paired bootstrap intervals with 95% simultaneous coverage over the three noise levels. Positive differences favor the candidate. The plans and sources were frozen before these runs. Several checkpoints were compared during development, and the intervals cover noise levels within one comparison. [Frozen plan](../../results/spectral-ca-boundary-v1/confirm-snr-plan.json)

| Model | Low noise (dB) | Middle noise (dB) | High noise (dB) | Repeat SNR Δ low / middle / high (dB) |
|---|---|---|---|---|
| [Normalized](../../results/unified-physics-v2/confirm-snr.json) | -2.94 [-3.24, -2.65] | -2.22 [-2.45, -2.00] | -1.75 [-1.93, -1.59] | -0.42 / -1.47 / -1.79 |
| [Physical materials](../../results/unified-physics-materials-v2/confirm-snr.json) | -4.06 [-4.37, -3.76] | -2.92 [-3.16, -2.70] | -2.31 [-2.49, -2.14] | 0.20 / -1.59 / -2.45 |
| [Calibrated](../../results/unified-physics-calibrated-v3/confirm-snr.json) | -2.11 [-2.32, -1.91] | -1.43 [-1.60, -1.27] | -1.05 [-1.20, -0.93] | -0.10 / -1.08 / -1.25 |
| [Wide-context](../../results/unified-physics-wide-v4/confirm-snr.json) | -1.43 [-1.60, -1.28] | -0.97 [-1.12, -0.85] | -0.75 [-0.87, -0.65] | -0.05 / -0.74 / -0.83 |
| [Measured geometry](../../results/unified-physics-geometry-v5/confirm-snr.json) | -2.02 [-2.22, -1.84] | -1.26 [-1.41, -1.12] | -0.80 [-0.91, -0.70] | 0.15 / -0.55 / -0.70 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/confirm-snr.json) | -2.15 [-2.36, -1.96] | -1.33 [-1.49, -1.20] | -0.87 [-0.99, -0.77] | 0.92 / 0.17 / 0.03 |

## Plaque and mesh

The plaque width is the median of 18 channel transitions across six edges on the registered horizontal star row. Each channel uses its own measured dark and bright levels. Midpoint spread is the median range of the three channel midpoints across those six edges. Excursions are fractions of the local transition height, reported as percentages and maximized across edges and channels. Adjacent rows and complete profiles are in each run. Even a physically correct rendering of an embossed edge has shading and a finite transition.

| Model | 10–90% width (px) | RGB midpoint spread (px) | Worst undershoot / overshoot / reversal (%) |
|---|---|---|---|
| Quality + EXIF CA | 4.13 | 0.60 | 0.01 / 0.57 / 0.00 |
| Quality + refined CA | 4.12 | 0.15 | 0.28 / 0.68 / 0.00 |
| Optical Joint | 3.39 | 0.11 | 0.94 / 1.88 / 0.00 |
| [Normalized](../../results/unified-physics-v2/plaque.png) | 2.34 | 0.14 | 1.06 / 0.50 / 0.00 |
| [Physical materials](../../results/unified-physics-materials-v2/plaque.png) | 2.40 | 0.17 | 0.63 / 2.18 / 1.81 |
| [Calibrated](../../results/unified-physics-calibrated-v3/plaque.png) | 2.38 | 0.13 | 0.31 / 0.97 / 0.00 |
| [Wide-context](../../results/unified-physics-wide-v4/plaque.png) | 2.58 | 0.10 | 0.00 / 0.20 / 0.00 |
| [Measured geometry](../../results/unified-physics-geometry-v5/plaque.png) | 2.78 | 0.12 | 0.00 / 0.65 / 0.00 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/plaque.png) | 2.61 | 0.07 | 0.00 / 0.52 / 0.00 |

Across the full plaque, Pearson correlation with the registered JPEG compares band-pass-filtered linear luminance. The reference has its own sharpening and tone curve. The last column measures the 10th-to-90th percentile spread inside each star in camera-linear DN16. It preserves evidence of shading.

| Model | Stars | Date | Gold letters | Rim | Wreath | Shields | Three star interior ranges (DN16) |
|---|---|---|---|---|---|---|---|
| Quality | 0.941 | 0.956 | 0.954 | 0.972 | 0.967 | 0.961 | 1078 / 1114 / 1368 |
| Optical Joint | 0.966 | 0.982 | 0.976 | 0.986 | 0.977 | 0.983 | 1308 / 1304 / 1614 |
| [Normalized](../../results/unified-physics-v2/plaque-regions.json) | 0.972 | 0.980 | 0.980 | 0.986 | 0.975 | 0.981 | 934 / 1198 / 1285 |
| [Physical materials](../../results/unified-physics-materials-v2/plaque-regions.json) | 0.971 | 0.983 | 0.981 | 0.987 | 0.979 | 0.983 | 1079 / 1481 / 1464 |
| [Calibrated](../../results/unified-physics-calibrated-v3/plaque-regions.json) | 0.970 | 0.985 | 0.979 | 0.988 | 0.975 | 0.984 | 1175 / 1417 / 1375 |
| [Wide-context](../../results/unified-physics-wide-v4/plaque-regions.json) | 0.969 | 0.984 | 0.977 | 0.987 | 0.974 | 0.985 | 1134 / 1302 / 1287 |
| [Measured geometry](../../results/unified-physics-geometry-v5/plaque-regions.json) | 0.969 | 0.984 | 0.973 | 0.986 | 0.975 | 0.984 | 1170 / 1279 / 1256 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/plaque-regions.json) | 0.970 | 0.985 | 0.977 | 0.987 | 0.978 | 0.984 | 1070 / 1222 / 1198 |

Each entry below gives coherent, phase-sensitive contrast for the two wire directions in one native 160×160 cab crop. The independent ISO 100 frame has different aperture and exposure time. The percentage measures resemblance at the registered mesh frequencies. Surface color, interruptions and intersection shape require native inspection. The second ISO 6400 prior is estimated from the station scene.

| Model | Nominal left (%) | Nominal right (%) | Transferred prior left (%) | Transferred prior right (%) |
|---|---|---|---|---|
| Quality | 6.0 / 7.6 | 18.8 / 12.4 | 15.0 / 16.6 | 24.3 / 19.9 |
| Optical Joint | 76.9 / 65.5 | 68.9 / 72.5 | 69.1 / 56.6 | 68.3 / 69.6 |
| [Normalized](../../results/unified-physics-v2/cab.png) | 8.6 / 8.6 | 21.8 / 15.3 | 10.9 / 18.9 | 30.9 / 28.3 |
| [Physical materials](../../results/unified-physics-materials-v2/cab.png) | 28.4 / 32.1 | 38.7 / 40.0 | 23.2 / 26.1 | 37.5 / 34.7 |
| [Calibrated](../../results/unified-physics-calibrated-v3/cab.png) | 36.8 / 28.9 | 57.3 / 39.6 | 33.8 / 34.0 | 58.4 / 45.3 |
| [Wide-context](../../results/unified-physics-wide-v4/cab.png) | 22.9 / 23.9 | 54.9 / 42.5 | 23.4 / 27.2 | 53.0 / 46.8 |
| [Measured geometry](../../results/unified-physics-geometry-v5/cab.png) | 21.4 / 28.7 | 50.9 / 43.3 | 18.1 / 26.4 | 45.6 / 46.7 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/cab.png) | 18.2 / 17.6 | 49.4 / 49.1 | 20.5 / 26.3 | 48.8 / 60.4 |

## Flat fields, texture leakage and highlights

The flat-field test measures spatial error over 96 exact synthetic smooth surfaces. The transfer tests insert a finite texture into a matched RAW and measure the response on the unchanged side, 6–12 pixels past its support. The three columns of percentages use an isolated family, a continuing crossing family and a photographed background. A small signed mean can coexist with noise or high-frequency error. Each receipt retains individual values and tail statistics.

| Model | Flat high-pass green / chroma (DN16) | Exterior transfer, isolated / crossing / photo (%) |
|---|---|---|
| Quality | 3.91 / 3.75 | 0.9 / 0.8 / 3.3 |
| [Normalized](../../results/unified-physics-v2/flat-nulls.json) | 26.76 / 27.83 | 2.6 / 2.7 / 0.7 |
| [Physical materials](../../results/unified-physics-materials-v2/flat-nulls.json) | 115.66 / 133.27 | 0.5 / 0.5 / 0.7 |
| [Calibrated](../../results/unified-physics-calibrated-v3/flat-nulls.json) | 16.84 / 20.33 | 2.1 / 2.6 / 1.3 |
| [Wide-context](../../results/unified-physics-wide-v4/flat-nulls.json) | 7.65 / 8.90 | 2.1 / 2.5 / 1.6 |
| [Measured geometry](../../results/unified-physics-geometry-v5/flat-nulls.json) | 8.41 / 10.14 | 2.1 / 2.7 / 1.3 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/flat-nulls.json) | 6.66 / 8.26 | 3.3 / 3.8 / 1.0 |

The 95th percentile takes the absolute transfer on individual exposures. The last column comes from a separate set of 96 known finite wires with a genuine interruption. It measures the response on the intact strands and how much remains inside the planted gap.

| Model | 95th percentile absolute exterior transfer, isolated / crossing / photo (%) | 95th percentile flat green / chroma (DN16) | Planted wire intact / absolute gap response (%) |
|---|---|---|---|
| Quality | 5.6 / 4.5 / 5.7 | 11.5 / 10.9 | 19.4 / 1.5 |
| [Normalized](../../results/unified-physics-v2/crossing-leakage.png) | 11.9 / 14.5 / 5.0 | 76.3 / 76.9 | 74.8 / 5.1 |
| [Physical materials](../../results/unified-physics-materials-v2/crossing-leakage.png) | 3.2 / 3.8 / 2.9 | 362.5 / 443.3 | 44.7 / 7.6 |
| [Calibrated](../../results/unified-physics-calibrated-v3/crossing-leakage.png) | 8.8 / 12.8 / 8.7 | 45.7 / 53.2 | 46.1 / 4.1 |
| [Wide-context](../../results/unified-physics-wide-v4/crossing-leakage.png) | 9.2 / 14.3 / 16.7 | 21.8 / 24.7 | 36.6 / 3.5 |
| [Measured geometry](../../results/unified-physics-geometry-v5/crossing-leakage.png) | 9.2 / 10.4 / 11.6 | 23.8 / 28.3 | 35.3 / 3.3 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/crossing-leakage.png) | 12.4 / 16.8 / 7.5 | 19.3 / 23.5 | 36.5 / 3.3 |

The headroom panel scores the rendered image after increasing scene exposure. A censored observation gives a lower bound on one measured site. The test includes bright colored surfaces and sensor-dependent clipping.

| Model | Display PSNR at 1× / 2.5× / 6× exposure (dB) | Colored highlight MAE at 2.5× |
|---|---|---|
| Quality | 42.04 / 42.17 / 41.28 | 0.0073 |
| [Normalized](../../results/unified-physics-v2/headroom.json) | 38.75 / 37.94 / 37.38 | 0.0116 |
| [Physical materials](../../results/unified-physics-materials-v2/headroom.json) | 37.42 / 36.49 / 33.99 | 0.0127 |
| [Calibrated](../../results/unified-physics-calibrated-v3/headroom.json) | 39.65 / 38.46 / 36.77 | 0.0107 |
| [Wide-context](../../results/unified-physics-wide-v4/headroom.json) | 40.39 / 38.80 / 36.86 | 0.0101 |
| [Measured geometry](../../results/unified-physics-geometry-v5/headroom.json) | 39.52 / 38.35 / 36.98 | 0.0106 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/headroom.json) | 39.47 / 38.16 / 36.02 | 0.0111 |

A separate test inserts faint, finite patterns into frozen Bayer measurements of the real platform overcast sky and IFC open sky. For six draws per photograph, the exterior column gives mean absolute coherent transfer 6–12 pixels beyond the boundary. The distant column measures the high-pass RMS change 24–48 pixels beyond it. Both sides of each intervention share the original sensor noise.

| Model | Platform exterior (%) | Platform distant RMS (DN16) | IFC exterior (%) | IFC distant RMS (DN16) |
|---|---|---|---|---|
| Quality | 0.55 | 0.1 | 0.99 | 0.0 |
| Optical Joint | 0.57 | 0.1 | 0.51 | 0.0 |
| [Normalized](../../results/unified-physics-v2/real-sky-transfer.json) | 1.40 | 3.9 | 0.37 | 0.6 |
| [Physical materials](../../results/unified-physics-materials-v2/real-sky-transfer.json) | 3.30 | 8.8 | 0.57 | 1.3 |
| [Calibrated](../../results/unified-physics-calibrated-v3/real-sky-transfer.json) | 3.60 | 8.0 | 0.50 | 0.7 |
| [Wide-context](../../results/unified-physics-wide-v4/real-sky-transfer.json) | 4.95 | 8.6 | 0.66 | 0.4 |
| [Measured geometry](../../results/unified-physics-geometry-v5/real-sky-transfer.json) | 5.17 | 6.9 | 0.59 | 0.3 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/real-sky-transfer.json) | 6.46 | 7.1 | 0.97 | 0.2 |

## Calibration accuracy

The 96-image lens test has a known detector-space CA vector and PSF. It covers simple and spatially varying optics, a −2 to +4 EV exposure range, correct and reversed priors, and genuinely blind inference. Displacement errors below are native pixels per color. The blind zero baseline predicts zero displacement everywhere. The supplied baseline uses the perturbed calibration without the learned correction. The linked receipts include absolute error on 126,273 saturated sites.

| Model | Blind zero baseline R/B (px) | Blind learned R/B (px) | Supplied R/B (px) | Learned with prior R/B (px) | Blind RGB sigma MAE (px) |
|---|---|---|---|---|---|
| [Normalized](../../results/unified-physics-v2/lens-estimates.json) | 0.77 / 0.86 | 0.77 / 0.86 | 0.07 / 0.08 | 0.07 / 0.08 | 0.56 |
| [Physical materials](../../results/unified-physics-materials-v2/lens-estimates.json) | 0.77 / 0.86 | 0.77 / 0.87 | 0.07 / 0.08 | 0.07 / 0.09 | 0.42 |
| [Calibrated](../../results/unified-physics-calibrated-v3/lens-estimates.json) | 0.77 / 0.86 | 0.77 / 0.86 | 0.07 / 0.08 | 0.07 / 0.08 | 0.44 |
| [Wide-context](../../results/unified-physics-wide-v4/lens-estimates.json) | 0.77 / 0.86 | 0.77 / 0.87 | 0.07 / 0.08 | 0.07 / 0.09 | 0.41 |
| [Measured geometry](../../results/unified-physics-geometry-v5/lens-estimates.json) | 0.77 / 0.86 | 0.51 / 0.60 | 0.07 / 0.08 | 0.07 / 0.08 | 0.34 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/lens-estimates.json) | 0.77 / 0.86 | 0.51 / 0.61 | 0.07 / 0.08 | 0.07 / 0.08 | 0.37 |

The dedicated geometry control also measures the tendency to invent displacement on sharp photographs captured through simulated zero-CA optics. Its 96 zero-field photographs are drawn independently from the 96 mixed-field observations. The linked receipts compare identical inputs to the calibrated parent and give paired source-bootstrap intervals. The earlier models have additional [zero-field measurements](../../results/unified-physics-calibrated-v3/zero-ca.json).

| Checkpoint | Mixed shifts R/B (px) | One color ≥1 px R/B (px) | False shifts with zero CA R/B (px) | Zero-CA PSNR blind / known zero (dB) |
|---|---|---|---|---|
| [Wide-context](../../results/unified-physics-wide-v4/paired-geometry.json) | 0.77 / 0.87 | 1.30 / 1.45 | 0.03 / 0.03 | 44.80 / 44.84 |
| [Measured geometry](../../results/unified-physics-geometry-v5/paired-geometry.json) | 0.51 / 0.60 | 0.77 / 0.92 | 0.15 / 0.15 | 44.13 / 44.85 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/paired-geometry.json) | 0.51 / 0.61 | 0.78 / 0.93 | 0.15 / 0.15 | 44.01 / 44.76 |

## Checkpoints and native evidence

Every evaluated checkpoint uses the EMA, exported to FP16 storage and promoted to FP32 parameters on load. Canonical metrics use CUDA IEEE FP32. Photographic exports use the recorded mixed-precision tiled policy. Training times exclude numerical evaluation and real-photo export. The materials study starts at update 4,000 of the normalized run. Its receipt counts 4,000 additional updates and 23,000 additional examples. The calibration, wide-context, measured-geometry and independent-repeat receipts count updates since their respective parent checkpoints. [First-stage handoff](../../results/unified-physics-v2/colab-handoff.json)

| Model | Recorded update | Examples in timed stage | Training (min) | Evaluated export SHA256 prefix | Source FP32 EMA prefix |
|---|---|---|---|---|---|
| [Normalized](../../results/unified-physics-v2/training.json) | 24000 | 180,000 | 25.9 | `478546c120ea` | `ecee2702f4ae` |
| [Physical materials](../../results/unified-physics-materials-v2/training.json) | 8000 | 23,000 | 12.5 | `2e5f5e82bf0c` | `d89ed707a07b` |
| [Calibrated](../../results/unified-physics-calibrated-v3/training.json) | 12000 | 92,000 | 23.4 | `b0416bf47093` | `98f1b978340e` |
| [Wide-context](../../results/unified-physics-wide-v4/training.json) | 16000 | 128,000 | 33.8 | `b80bc1e18d60` | `7e51b14f842f` |
| [Measured geometry](../../results/unified-physics-geometry-v5/training.json) | 12000 | 96,000 | 39.3 | `31de2944f31e` | `0932c0d597ae` |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/training.json) | 18000 | 144,000 | 46.3 | `606cd5b2dd1c` | `bfa905813eee` |

Wall-clock export times below give the full 102 MP train frame followed by the registered 475×244 plaque ROI. Each entry averages two fresh CLI invocations on the GB10, with cached weights, opposite execution orders, RAW decoding, normal noise and metadata handling, and 16-bit TIFF output. The source, ROI, checkpoint and per-invocation times are bound in each row. The default embedded-profile and forced-blind columns share the same blur treatment.

| Checkpoint | Matched Quality (s) | Unified, embedded CA (s) | Unified, blind CA (s) |
|---|---|---|---|
| [Normalized](../../results/unified-physics-v2/timings.json) | 38.27 / 4.66 | 32.12 / 2.93 | — |
| [Physical materials](../../results/unified-physics-materials-v2/timings.json) | 38.27 / 4.66 | 31.39 / 3.00 | — |
| [Calibrated](../../results/unified-physics-calibrated-v3/timings.json) | 38.27 / 4.66 | 31.51 / 2.96 | — |
| [Wide-context](../../results/unified-physics-wide-v4/timings.json) | 34.21 / 4.85 | 32.37 / 3.14 | — |
| [Measured geometry](../../results/unified-physics-geometry-v5/timings.json) | 34.02 / 4.63 | 30.32 / 2.93 | 30.38 / 3.04 |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/timings.json) | 31.09 / 4.60 | 30.20 / 2.99 | 30.64 / 2.92 |

Each run contains all 37 fixed regions plus the separate Q2, Sony and GFX50R replay. Camera JPEGs keep their own rendering. The ISO 100 cab and platform photographs are independent exposures. The four exact targets include bark, fur, the Almaty rooftop and Handorf façade. The fixed-run receipts bind the individual PNGs, camera-linear arrays, sources, coordinates and display transforms.

| Run | Platform | Cab | IFC +4 EV | IFC | IFC | Plaque +2 EV | Star row | Frozen targets | Three cameras |
|---|---|---|---|---|---|---|---|---|---|
| [Normalized](../../results/unified-physics-v2/fixed-run.json) | [Platform](../../results/unified-physics-v2/platform.png) | [Cab + JPEGs](../../results/unified-physics-v2/cab.png) | [IFC 700](../../results/unified-physics-v2/ifc-iso700.png) | [1600](../../results/unified-physics-v2/ifc-iso1600.png) | [2500](../../results/unified-physics-v2/ifc-iso2500.png) | [Plaque](../../results/unified-physics-v2/plaque.png) | [RGB rows](../../results/unified-physics-v2/star-profiles.png) | [Exact targets](../../results/unified-physics-v2/exact-targets.png) | [Other cameras](../../results/unified-physics-v2/three-cameras.png) |
| [Physical materials](../../results/unified-physics-materials-v2/fixed-run.json) | [Platform](../../results/unified-physics-materials-v2/platform.png) | [Cab + JPEGs](../../results/unified-physics-materials-v2/cab.png) | [IFC 700](../../results/unified-physics-materials-v2/ifc-iso700.png) | [1600](../../results/unified-physics-materials-v2/ifc-iso1600.png) | [2500](../../results/unified-physics-materials-v2/ifc-iso2500.png) | [Plaque](../../results/unified-physics-materials-v2/plaque.png) | [RGB rows](../../results/unified-physics-materials-v2/star-profiles.png) | [Exact targets](../../results/unified-physics-materials-v2/exact-targets.png) | [Other cameras](../../results/unified-physics-materials-v2/three-cameras.png) |
| [Calibrated](../../results/unified-physics-calibrated-v3/fixed-run.json) | [Platform](../../results/unified-physics-calibrated-v3/platform.png) | [Cab + JPEGs](../../results/unified-physics-calibrated-v3/cab.png) | [IFC 700](../../results/unified-physics-calibrated-v3/ifc-iso700.png) | [1600](../../results/unified-physics-calibrated-v3/ifc-iso1600.png) | [2500](../../results/unified-physics-calibrated-v3/ifc-iso2500.png) | [Plaque](../../results/unified-physics-calibrated-v3/plaque.png) | [RGB rows](../../results/unified-physics-calibrated-v3/star-profiles.png) | [Exact targets](../../results/unified-physics-calibrated-v3/exact-targets.png) | [Other cameras](../../results/unified-physics-calibrated-v3/three-cameras.png) |
| [Wide-context](../../results/unified-physics-wide-v4/fixed-run.json) | [Platform](../../results/unified-physics-wide-v4/platform.png) | [Cab + JPEGs](../../results/unified-physics-wide-v4/cab.png) | [IFC 700](../../results/unified-physics-wide-v4/ifc-iso700.png) | [1600](../../results/unified-physics-wide-v4/ifc-iso1600.png) | [2500](../../results/unified-physics-wide-v4/ifc-iso2500.png) | [Plaque](../../results/unified-physics-wide-v4/plaque.png) | [RGB rows](../../results/unified-physics-wide-v4/star-profiles.png) | [Exact targets](../../results/unified-physics-wide-v4/exact-targets.png) | [Other cameras](../../results/unified-physics-wide-v4/three-cameras.png) |
| [Measured geometry](../../results/unified-physics-geometry-v5/fixed-run.json) | [Platform](../../results/unified-physics-geometry-v5/platform.png) | [Cab + JPEGs](../../results/unified-physics-geometry-v5/cab.png) | [IFC 700](../../results/unified-physics-geometry-v5/ifc-iso700.png) | [1600](../../results/unified-physics-geometry-v5/ifc-iso1600.png) | [2500](../../results/unified-physics-geometry-v5/ifc-iso2500.png) | [Plaque](../../results/unified-physics-geometry-v5/plaque.png) | [RGB rows](../../results/unified-physics-geometry-v5/star-profiles.png) | [Exact targets](../../results/unified-physics-geometry-v5/exact-targets.png) | [Other cameras](../../results/unified-physics-geometry-v5/three-cameras.png) |
| [Independent sensor repeats](../../results/unified-physics-repeats-v6/fixed-run.json) | [Platform](../../results/unified-physics-repeats-v6/platform.png) | [Cab + JPEGs](../../results/unified-physics-repeats-v6/cab.png) | [IFC 700](../../results/unified-physics-repeats-v6/ifc-iso700.png) | [1600](../../results/unified-physics-repeats-v6/ifc-iso1600.png) | [2500](../../results/unified-physics-repeats-v6/ifc-iso2500.png) | [Plaque](../../results/unified-physics-repeats-v6/plaque.png) | [RGB rows](../../results/unified-physics-repeats-v6/star-profiles.png) | [Exact targets](../../results/unified-physics-repeats-v6/exact-targets.png) | [Other cameras](../../results/unified-physics-repeats-v6/three-cameras.png) |

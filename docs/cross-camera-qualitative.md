# Leica Q2, Sony a7R II and GFX50R at native resolution

## Current comparisons

Reviewed December 20, 2026. These six photographic crops compare **Quality**, the bundled **Unified V7** DRUNet and **Unified Stage 2** NAFNet. Each 160×160 panel uses the same visible sensor coordinates and input-only noise estimate. All three ran on CPU in FP32 with tiles placed on the full sensor grid. These are visual checks on development captures. The [known and unseen CFA scores](performance-history.md) use separate measured data.

![Two native crops each for Leica Q2, Sony a7R II and Fujifilm GFX50R with noisy Malvar, Quality, Unified V7 and Unified Stage 2](comparisons/unified-stage2/camera-gains.png)

On the lower Leica crop, the bright rock fleck has less blue and yellow separation in the Unified panels than in Quality. Its edges remain soft. The Sony panel seam is faint but visible at 0 EV. Window rims are similar across all three. The GFX50R expansion joint stays narrow, and S2 leaves a little more fine variation in the concrete. These photographs have no clean reference to distinguish texture from residual noise.

The first board uses the [original gallery](#fixed-inputs-and-display) display gains of ×2 for Leica and GFX50R and ×1 for Sony. The [brighter board](comparisons/unified-stage2/three-cameras.png) matches the [earlier V7 comparison](results/unified-frame-v7/three-cameras.png). That renderer interpreted the same configuration values as stops, giving +2 EV for Leica and GFX50R and +1 EV for Sony. Both new boards use identical floating-point predictions. The amount of white clipping in the Sony preview depends on that display choice.

[Source and noise settings](../configs/real-camera-qualitative.json) · [Weights, tile policies and crop hashes](comparisons/unified-stage2/three-cameras.json) · [Display multipliers and panel coordinates](comparisons/unified-stage2/camera-gains.json) · [Rebuild instructions](fixed-qualitative.md#additional-cpu-replays) · [GFX100S comparisons](comparisons/unified-stage2/README.md)

## Previous three-camera studies

**November 30, 2026 review.** V120 Small and Corpus 100k keep the narrow concrete joint and finer surface variation on the GFX50R. Both released RawNIND outputs show a wider, softer joint and coarser shading on that wall. The Leica’s dark rock contours and the Sony’s window edges remain soft across methods. The six fixed regions have no clean reference. Differences in visible texture cannot establish how much of it is true detail.

The camera-fusion 16k, continuous 16k, measured PSF kernel 8k and PSF-initialized 12k endpoints preserve the narrow GFX concrete joint and its nearby surface grain. The glint on the Leica rock remains broad. The bright Sony fuselage clips to white in the registered crop and the neighboring panel edges remain soft. These six crops have no exact reference. [Camera fusion](results/camera-fusion-16000/three-cameras.png) · [Continuous 16k](results/continuous-long-16000/three-cameras.png) · [Measured kernel](results/measured-output-8000/three-cameras.png) · [PSF-initialized](results/psf-initialized-12000/three-cameras.png)

The projected-teacher 12k model preserves the GFX concrete seam and leaves the Q2 rock glints and Sony window rims soft. [All six native crops](results/projected-teacher-12000/three-cameras.png) · [Training and panel comparison](comparisons/unified-frame/optical-teacher-controls.md)

The [16k camera-source](results/source-radiance-16000/three-cameras.png), [12k paired sharp-target](results/identifiable-psf-12000/three-cameras.png) and [calibrated blind-lens](results/blind-presence-12000/three-cameras.png) outputs preserve the diagonal concrete seam and broad Leica rock shading. Fine Sony detail remains soft. The [packed camera anchor](results/packed-camera-anchor-7500/three-cameras.png) leaves colored speckles in the GFX concrete. [Training and matched panels](comparisons/unified-frame/sensor-training-controls.md)

[The continuous 12k, independent readout 4k, block-color 10k and ungated blind-optics 12k panels](comparisons/unified-frame/sensor-training-controls.md) preserve the GFX wall seam while softening the Q2 rock highlight and Sony window rims. [Continuous 12k native board](results/continuous-long-12000/three-cameras.png) · [Independent readouts](results/paired-read-4000/three-cameras.png)

[Continuous sensor and optical teaching](comparisons/unified-frame/sensor-training-controls.md) also include both positions for each of these three cameras. The 10k model retains the GFX seam, softens the Q2 rock highlights and leaves the Sony window rims diffuse. [10k native comparisons](results/continuous-long-10000/three-cameras.png)

The [repeat-variance, translated-surface and fitted-optics review](comparisons/unified-frame/photo-variance-phase.md#native-detail-and-false-texture) includes the same six native ROIs on all three cameras. The Sony windows remain soft and the GFX wall seam is distinct. [Q2, a7R II and GFX 50R at the 8.8k fitted endpoint](results/psf-channel-8800/three-cameras.png)

The matched 64k green-spectrum model produces a cleaner Q2 rock edge, similar Sony window contours and persistent GFX 50R surface grain. [Green-spectrum three-camera board](results/unified-frame-spectrum-v9/three-cameras.png) · [Full native review](comparisons/unified-frame/spectrum.md)

The 64,000-update attention model reduces blue/yellow separation on the Q2 rock edge. Sony window contours and GFX 50R concrete grain remain close to Quality. [Six native cross-camera crops](results/unified-frame-v7/three-cameras.png)

The 13,000-update sensor-frame material branch retains the Sony window boundaries and has less color separation along the Q2 ridges. [Native Q2, Sony and GFX 50R comparisons](results/unified-frame-factorial-v8/three-cameras.png) · [Material training review](comparisons/unified-frame/factorial.md#registered-native-crops)

The [standalone joint-restoration study](comparisons/unified-physics/README.md#checkpoints-and-native-evidence) replays both crops per camera and compares each checkpoint to Quality and Optical Joint. Its boards keep the Q2 rock, Sony window edges and GFX50R concrete at native resolution.

The [1472-pixel mixed native export](native-corpus-budget.md#real-camera-review) was inspected on all six fixed crops. The Q2 contours stay soft, the Sony window shapes survive, and the GFX50R seam and surface texture remain visible. The linked report also includes ten 100% windows from five public 100 MP captures.

The [completed native Corpus 100k review](native-corpus-100k.md#completed-100000-update-retrain) includes both windows per camera. Its Q2 surfaces look soft, the Sony windows remain distinct against smooth fuselage paint, and the GFX50R concrete retains its joint and grain.

The [packed-Bayer and flow review](packed-unfolded-review.md#native-capture-review) includes the six fixed Q2, Sony and GFX50R regions for all four new endpoints alongside Corpus. The GFX50R joint stays visible with additional colored grain in the wall.

The [Corpus 100k scene-detail review](scene-detail.md#standing-gfx100s-review) rerendered all six regions. The two Q2 rock crops changed by less than 0.7 DN16 RMS. Both Sony windows and both GFX50R concrete crops reproduced plain Corpus exactly. [Six native boards and camera bindings](results/scene-detail-v2/publication.json)

The [adaptive DINO preview boards](gb10-adaptive-preview.md#three-other-camera-captures) compare both current checkpoints at 512 and 1152 pixels on the same six windows. The rock and window edges stay soft and the GFX50R concrete joint remains visible. The earlier [fused Malvar check](gb10-malvar.md#fixed-scores-and-native-comparisons) reproduced all 9,437,184 RGB16 values in the native-preview region exports shown below.

## Earlier V120 and Corpus comparisons

Each row of a board is one unscaled 160 × 160 crop. The first column is the noisy WB-aware Malvar rendering. In the fixed-context boards, every method receives the same 512 × 512 Bayer input and runs in CPU FP32. RawNIND uses its released pre-upsampled or half-resolution weights with the established input-only CFA-channel gain. V115, V120, V131, V132 and Corpus use their own final EMA weights. All prior comparator panels were rendered again from their saved floats and checked against the original display pixels. [Inputs, checkpoint identities and panel hashes](results/sensor-roi-v1/gallery.json)

| Camera | V115, V120, Corpus and both RawNIND variants | V120 and two continuations | V120 and Corpus full exports at 512 and 1152 |
| --- | --- | --- | --- |
| Leica Q2, ISO100 | [Dark rocks](images/sensor-roi-v1/q2-current.png) | [V120, V131, V132](images/sensor-roi-v1/q2-continuations.png) | [Full-frame grid](images/sensor-roi-v1/q2-exports.png) |
| Sony a7R II, ISO400 | [Fuselage and windows](images/sensor-roi-v1/a7rii-current.png) | [V120, V131, V132](images/sensor-roi-v1/a7rii-continuations.png) | [Full-frame grid](images/sensor-roi-v1/a7rii-exports.png) |
| GFX50R, ISO100 | [Concrete texture and joints](images/sensor-roi-v1/gfx50r-current.png) | [V120, V131, V132](images/sensor-roi-v1/gfx50r-continuations.png) | [Full-frame grid](images/sensor-roi-v1/gfx50r-exports.png) |

![GFX50R concrete, two native regions across noisy Malvar, V115 Small, V120 Small, Corpus 100k and both RawNIND variants](images/sensor-roi-v1/gfx50r-current.png)

The Leica boards retain the bright fleck and broad diagonal relief after the fine grain disappears. The Sony fuselage line is faint even in the noisy input. V120 and Corpus smooth the surface and preserve the small glint, while window outlines remain broad. On the concrete, the difference between V120 and pre-upsampled RawNIND is 2.76 and 4.55 sRGB8 codes RMS in the upper-left and lower-right regions. The V120–Corpus differences there are 0.33 and 0.39 codes. These measure disagreement between images. V131 and V132 show little visible separation from V120 in the fixed views.

The export boards use the same sensor coordinates and display settings in full, decoded RGB16 TIFFs. The 512-pixel profile uses standard TensorRT FP16 with batch four. The 1152-pixel profile uses the FP16 encoder with batch one. Both use 64-pixel overlap, single view, full DINO and the published noise coefficients. Changing the profile moved the six selected crops by at most two display codes per channel on each checkpoint. The two checkpoints need 1–16 tiles to export the 512 × 512 context with the native region option. Every output sample matched its full-frame TIFF at the same headroom. [Export measurements and command](sensor-roi.md) · [Fixed inputs and display](#fixed-inputs-and-display)

The Q2, Sony and GFX50R captures are owner-provided development photographs. The scored 72/90 camera panels and the separate [platform](gfx-qualitative.md) and [fine cab mesh](gfx-green-mesh.md) reviews have their own sources and targets.

## Historical V104, V114 and V115 gallery

**V114 Tiny and V115 Small were compared on all three cameras,**
alongside retained V104 and both released RawNIND variants. Tiny/Small look
close to each other and to V104 here. All three preserve finer-looking concrete
texture than RawNIND, while Q2 shadows and Sony windows remain soft. These six
fixed low-ISO regions establish no large new qualitative gain over V104.
[Current choices](current-model.md) · [Complete Tiny/Small quality and exact-GT crops](v114-v115-quality.md).

Each cell is an unchanged **160×160 native sensor-pixel crop**. Rows are the
fixed upper-left/lower-right regions; columns are noisy Malvar, V104, V114 Tiny,
V115 Small, RawNIND pre-upsampled and RawNIND half-resolution. Both RawNIND
variants use input-only CFA-channel gain matching. There is **no clean reference**:
both are restorations of the same noisy capture, **not GT**. No pixelwise quality
score is reported. The [released-reference comparison](rawnind-variants.md)
identifies the distinct architectures and weights.
Open the original PNG at 100% if the browser fits the board to its window.

[All 24 native triplets and metadata](images/current-cameras-v114-v115/manifest.json) ·
[Execution, float-render verification and actual-viewing receipt](results/cross-camera-v114-v115-current-v1.json) ·
[Independent saved-array/publication checks](results/cross-camera-v114-v115-publication-v1.json).

The [V102/V104 gallery](images/current-cameras-v102-v104/manifest.json) and
[original receipt](results/cross-camera-v104-current-v1.json) retain their bytes.

The previous [V100/V102/V103 gallery](images/current-cameras-v102-v103/manifest.json)
and its [receipt](results/cross-camera-v102-v103-current-v1.json) remain available.

Earlier [Q2](images/current-cameras/q2-comparison.png),
[Sony](images/current-cameras/a7rii-comparison.png) and
[GFX50R](images/current-cameras/gfx50r-comparison.png) boards preserve the
V43/V84/V100 comparisons and their [original receipt](results/cross-camera-current-v1.json).

## Leica Q2: rocks and shadows

![Q2: noisy, V104, V114 Tiny, V115 Small and both RawNIND variants; no GT](images/current-cameras-v114-v115/q2-comparison.png)

The methods suppress fine grain but leave soft dark rock structure. These
crops do not show a clear overall separation between V104, V114 and V115.

## Sony a7R II: airplane fuselage

![Sony a7R II: noisy, V104, V114 Tiny, V115 Small and both RawNIND variants; no GT](images/current-cameras-v114-v115/a7rii-comparison.png)

All methods remove fuselage grain. Windows, joints and highlights remain soft;
V104, Tiny and Small differ little at native size. The noisy input already has
soft window edges.

## GFX50R: concrete architecture

![GFX50R: noisy, V104, V114 Tiny, V115 Small and both RawNIND variants; no GT](images/current-cameras-v114-v115/gfx50r-comparison.png)

The joint models retain finer-looking concrete-surface variation and thinner,
more coherent joints than both RawNIND variants, which look coarser and more
mottled here. V104, Tiny and Small look close to each other. Without a
clean reference, not every retained fluctuation can be established as true
surface detail. The [exact synthetic detail gallery](heldout-detail.md) provides
a complementary check with known targets.

## Fixed inputs and display

This section records the historical 512 px context test. The new [full-grid comparison](#current-comparisons) uses the same camera estimates and sensor rectangles.

| Camera | ISO | CFA | Shot estimate | Read variance | Display | Sensor context xywh |
| --- | ---: | --- | ---: | ---: | --- | --- |
| LEICA Q2 | 100 | GBRG | 4.3728329e-05 | 1.60487778e-07 | ×2 (+1EV) | [250,4054,512,512] |
| ILCE-7RM2 | 400 | RGGB | 8.19833844e-05 | 1.20619875e-07 | ×1 | [3984,2978,512,512] |
| GFX 50R | 100 | RGGB | 1.94142414e-05 | 1.64130628e-07 | ×2 (+1EV) | [1656,1552,512,512] |

Noise coefficients are the existing input-only Haar/flat-patch estimates,
not dedicated camera calibration. The [fixed selection](../configs/real-camera-qualitative.json)
records source SHA256s, noise profiles and regions. Native ROIs are
[64,64,160,160] and [256,256,160,160] inside each context. Even context origins
preserve CFA phase. Source coordinates are unrotated visible-sensor pixels.
These are 512-pixel context restorations, not full-frame results.

WB, camera matrix and display exposure are identical across methods. Sony uses
×1 to avoid clipping its white fuselage in the display; Q2/GFX50R use ×2.
No resizing, sharpening or method-specific exposure fitting is applied.
All inference in this historical comparison is CPU FP32. Joint models use their final EMAs; RawNIND uses the
released weights. Full hashes and effective configurations are in the manifest:

| Method | Selected endpoint | Checkpoint SHA256 prefix |
| --- | --- | --- |
| V104 | Fixed final20000 reviewed-corpus continuation EMA | 8a3a7d94f2b1 |
| V114 Tiny | Fixed final20000 Tiny continuation EMA | 2285c84b7015 |
| V115 Small | Fixed final20000 fitted-Small continuation EMA | fee5d05c599c |
| RawNIND pre-upsampled | Publisher weights, observed-CFA channel gain | 3d8d5fab966f |
| RawNIND half-resolution | Earlier publisher weights, observed-CFA channel gain | c1f7de3de24c |

All **36 distinct cells** in these three published boards were viewed at native
resolution. The 21 retained float32 contexts reproduce all 72 triplet panels
exactly after display rendering: 5,529,600 RGB8 channel values. Twelve contexts—
Bilinear, Malvar, half-resolution RawNIND and V104 on each capture—are reused
byte-for-byte. All six V104 triplet PNGs retain identical bytes. Shared noisy
and half-resolution RawNIND panels match across all restored methods.

Only **nine new CPU predictions** were made: three per current model and three
for the stronger released reference, with six DINO encoder calls. Each joint
model loads its exact 91-tensor final EMA and the pinned official frozen Tiny
or Small encoder. Measured CFA sites in the saved Bilinear RGB
reconstruct the original packed samples; the fingerprints of all five inputs
(samples, variance, CFA, WB and matrix) match the preceding execution exactly.
Weights, configuration, parameter identities, inputs and per-forward Torch RNG
stayed unchanged. Two CPU cores/nice10 kept this separate from the original
V117/V118 GPU training. Rendering forbids Torch module calls; no neural work is
repeated for assets or verification. Single view/hot-pixel repair off; no CUDA
or full-frame/timing comparison is added. RawNIND uses publisher ADC normalization
and input-only gain matching, with no explicit shot/read input.

The three cached RAWs total 218.7MiB in `.cache/real-camera-qualitative/`.
This refresh decoded **no RAWs** and read no originals. Exact source
hashes/filenames are absent from the current 90,864-source Commons, native and
corrected-paired training manifests. The earlier seven-manifest audit remains
preserved. These are existing development selections, with no complete
near-scene independence or strict-unseen claim. Photos by the project owner,
used with permission; public artifacts contain small crops and provenance.

## Reproduce

Use the [additional CPU replay commands](fixed-qualitative.md#additional-cpu-replays) for Stage 2 and bundled V7. For the earlier V114 and V115 test, source `scripts/env.sh` and run the original comparison helper.

```bash
uv run --no-sync python scripts/compare_raw_crops.py \
  configs/real-camera-qualitative.json \
  /mnt/external/demosaic/models/v114-final20000.pt \
  /mnt/external/demosaic/V112-continuations-20261024-v2/V115/train/V115/last.pt \
  --rawnind /mnt/external/demosaic/references/rawnind-preupsample-20261023-v1 \
  --rawnind-gain-modes cfa-channel --device cpu --precision float32 \
  --output /mnt/external/demosaic/three-camera-current-replay
```

The public helper decodes the cached RAWs and computes the requested models.
The completed refresh instead uses the retained inputs and adds only the nine
new predictions. Its frozen worker, plan, raw predictions, rendering/publication
sources and per-case completion receipts are in
`.cache/current-quality-20261023-v1/three-camera-V114-V115-CPU-v1/`.
The plan pins 61 implementation/reference files and 29 input bindings. Successful
predictions are retained before rendering and are never rerun for bookkeeping.
The [earlier V43 execution receipt](results/cross-camera-v43-qualitative.json)
and timestamped diary preserve historical evidence.

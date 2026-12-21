# Training data, augmentation and sampling

Reviewed December 20, 2026. [Checkpoint selection](current-model.md) · [Architecture](architecture.md) · [Native comparisons](comparisons/unified-stage2/README.md)

## Corpus-v2 for the NAFNet continuation

The [80k NAFNet](results/native-nafnet-warm-080000/report.md) supplied the starting weights. [Stage 1B](results/native-nafnet-warm-corpus-v2-240000/report.md) trained for another 240,000 updates at effective batch 32, split evenly between 256×256 and 320×320 photo patches. The weighted photo split contains 117,213 Commons images. The domain mix is 75% photo, 15% paired camera, 5% camera-native, 3% PixelShift and 2% synthetic flat or sloping exposures.

[Stage 2](results/native-nafnet-corpus-v2-optics-024000/report.md) froze the Stage 1B network and trained a small optical head for 24,000 updates of 16 observations each. Pairs share the detector codes and vary the requested optical response, with Gaussian and circular-pupil blur. [Training recipe and speck investigation](nafnet-continuation.md)

The [corpus-v2 release](corpus-v2.md) also includes 197 public CC0 and 80 private camera-linear RAW targets. The continuation kept the earlier 106-source camera bank. The [detail run](nafnet-detail.md) uses the expanded 277-source bank. Its results are separate from Stage 2.

## Data used by Fast and Quality

Both networks trained for 100,000 updates with 16 targets per update. About half the batches draw from the Commons and procedural branch, one quarter from low-noise camera RAW targets with simulated noise, and one quarter from registered noisy/low-noise RAW pairs. The ordinary photo set comprises 90,778 training images. The nine-block Fast retrain visited every one at least five times. The two Ochanomizu capture families and their siblings were held out. [Exact source coverage](results/native-corpus-100k/step100000/coverage.json) · [All Commons credits](credits/README.md) · [Fast and Quality architecture](architecture.md#fast-and-quality)

## Standalone Unified training

The earlier 32.95M Unified model starts from transferred DRUNet weights and fits its signed-GAT sensor input and residual output to teacher observations. All layers then train together. The optical simulator warps red and blue before Bayer sampling, integrates finite pixel area, varies channel blur and applies Poisson–Gaussian noise and ADC clipping. A censored detector likelihood supervises clipped observations. Registered camera pairs use their measured-site validity masks. [Original training and comparisons](comparisons/unified-physics/README.md)

The sensor-frame DRUNet takes its backbone from the wide-context endpoint and its lens encoder from the measured-geometry endpoint. All weights are trainable. Native crops traverse the shuffled source bank in order. Other updates include training photographs under a shared simulated radial lens, dark scenes with finite lights and channel-specific clipping, measured camera pairs, and independent sensor reads of finite materials. [64,000-update attention training and evaluation](comparisons/unified-frame/README.md)

The matched bottleneck comparison transfers shared raw parameters, EMA parameters and Adam moments at update 33,000. The remaining 31,000 updates use identical source draws, simulated lenses, noise, teacher and learning-rate schedules. A green-phase cross-spectrum projection takes the place of the stride-eight attention layer. Both endpoints have one restoration decoder. A separate 9k-to-13k control changes the training exposures to four independently read combinations of two finite materials. [Transfer and sensor-frequency comparison](comparisons/unified-frame/spectrum.md) · [Independent material control](comparisons/unified-frame/factorial.md)

## Other prepared research cohorts

The remaining sections document earlier data recipes and scheduling experiments. Their batch sizes, source counts, queues and optical settings describe the named studies. For current work see the [experiment index](experiments.md).

The earlier quality recipes used 256 px crops, batch 16, geometry before the final downsampling and no optical PSF augmentation. [Source review](current-source-loss-review.md)

The reviewed-region bank had 90,773 training photos and 37 reviewed regions,
including mixed white plumage, leaf veins and pale feather detail. The
[latest 40-source review](v125-v131-source-review-5600-9800.md) withholds one grainy
coastal source and adds one mixed-contrast leaf region, preserving all 36 prior
region objects. The inspection ledger reaches 2,083 IDs. Earlier painting and
processed-looking architectural exclusions remain preserved.
V134/V135 retain their33-region catalogue; CPU/CUDA checks pass and completed
production quality is unmeasured. Existing trials retain their frozen inputs:

| Trial | Commons sources / regions | Reviewed fraction within photographs |
| --- | --- | ---: |
| [V124/V125 mean-loss comparison](conditional-mean-training.md): historical control/treatment recipes |90,784 /20 |5% |
| [V131/V132 spatial comparison](raw-spatial-training.md): historical spatial recipes |90,781 /29 |50% |
| Prepared [V133 quota comparison](reviewed-quota-training.md) |90,781 /29 |5% |
| Prepared [V134/V135 cleaned data/order comparison](photo-epoch-training.md) |90,778 /33 |5%, with replacement versus epochs |

Corpus size is distinct from scheduled source diversity. The
[full 20k source audit](training-source-schedule-coverage.md) finds that the spatial
trial's 50% reviewed quota gives 56,256 draws to 29 sources and visits 46.36% of its
photo corpus. A 5% quota on the same seed/cohort would visit69.26%, based on
metadata only. This supports testing the quota at fixed architecture/data;
restoration quality under that change is unmeasured. V133 now queues that
quota-only20k comparison, reusing V131 and preserving the original trials.

An optional [ordinary-photo epoch order](photographic-epoch-order.md) now has a
full actual-reader audit on the prepared 90,778/33 set. At the same seed70/20k/B16
and 5% quota it visits all photos, versus 69.26% with replacement. Current jobs
keep their original sampling; the new order has no trained-quality result.
The [V134/V135 runner](photo-epoch-training.md) has four actual16+2 checks
complete and queues its 20k comparison and full endpoint/native reviews.

## Augmentation before the final reduction

The current `augmentation_downsample: 2` path is:

1. Decode the licensed source, honor EXIF/ICC, convert to linear sRGB and average
   4×4 source cells into a uint16 cache.
2. Choose a crop at least twice the final patch resolution. Apply exact quarter
   turns/flips at that higher resolution.
3. On the 20% projective branch, combine crop scaling and bounded rotation/shear
   in one resampling operation at twice the output resolution. Otherwise use
   area scaling there. Cached pixels are never stretched to admit a small source.
4. Apply the configured optical PSF, then average 2×2 linear cells to the final
   native 256 target. **Current Commons and native recipes set PSF probability 0.**
5. Optionally attenuate photographic contrast, then apply exposure/camera
   transforms, Bayer sampling, Poisson/read noise and 16-bit ADC simulation.

There is no geometric interpolation after the final reduction. Synthetic shapes,
weak textures and smooth controls use the same higher intermediate resolution.
Interpolation error is reduced, not eliminated; binning does not certify every
source free of grain, blur or processing. [Reader implementation](../src/demosaic/data.py).

Native camera-linear targets use `raw_clean_augmentation_downsample: 2`, preserving
their camera coordinates/color metadata. The current native manifest has 128
scenes,106 used for training. Corrected registered paired32 references use their
valid sensor masks and exact phase-preserving transforms; their dense RGB
estimates are not exact GT. [Native data](native-raw-targets.md) ·
[Paired masks/sampling](paired-camera-sampling.md).

## Reviewed photographic regions

`reviewed_roi_catalogue` binds each region to an exact active training source,
manifest/cache/crop hashes and an aligned512×512 bin4 context. Native256 takes
that context before augmentation and final area2; smaller patches stay within
it. The reader validates membership, dtype, shape, bounds and target hashes.
Resume rejects a changed catalogue or fraction.

`reviewed_roi_fraction` is conditional on a **photographic Commons draw**. It
does not replace flat or synthetic samples. Selection precedes cache loading:
an overridden photograph opens only its reviewed source. An independent selection
stream preserves untreated source and geometry draws. A fixed ordered
`photo_sampling_reference_manifest` uses rejection sampling for future exclusions
without changing unaffected identities. [Implementation](../src/demosaic/photo_sampling.py).

The [37-region future catalogue](../configs/low-contrast-training-rois-cleaned90773-v1.json)
preserves all 36 prior example objects and adds one mixed-contrast leaf context.
The actual reader visits all 37 regions in 89 reads, preserving 8,650,752 common
target values exactly. Its [native inspection and limits](v125-v131-source-review-5600-9800.md)
distinguish source contrast, augmented contrast and technical-quality concerns.
The parent 36-region catalogue is rebound to the same future 90,773 manifest only
for the reader control; exclusions and bank expansion can change identities.
The saved leaf draw at index617/seed687 is actually contrast-attenuated, with
254/256 eligible blocks below 5% fine-band contrast, including quiet areas. This
single sample does not establish training-wide weak-detail coverage.
V134/V135 keep the preceding wing-mesh/pitted-stone33-region bank and its source
order policy. These checks prove executable data binding, without a model-quality
gain or uniformly pristine source claim.

## Earlier recipe sampling and targets

The sampler selects a domain first. Approximately 25% of batches are paired RAW, 25% native-camera
synthetic and 50% Commons. Only the selected loader advances. Sample indices
retain their global step/B16 positions, workers start on first use, and prefetch
stops at the requested endpoint. Paired/native steps do not load or augment
discarded Commons batches. [Scheduling implementation](../src/demosaic/train.py).

Within Commons, the configured proportions mean:

| Option | Meaning |
| --- | --- |
| `flat_fraction: .10` |10% smooth fields/ramps |
| `synthetic_fraction: .20` |20% total synthetic, including the weak-texture quota |
| `weak_texture_fraction: .15` |15 percentage points within that20%;5% remains other synthetic |
| Remaining70% |Ordinary photographs or reviewed photographic regions |
| `photographic_low_contrast_fraction: .25` |25% conditional on photographs; preserve each channel mean while scaling deviations by a draw in[1/8,1/2] |
| `reviewed_roi_fraction` |A separate conditional photographic quota,5% or50% in the current controlled trials |

The remaining camera/exposure and physical-noise draws follow clean preparation.
All Bayer phases, signed noise/black handling, broad camera matrices, WB and
highlight behavior retain their recipe-specific settings. Per-step deterministic
data seeds prevent earlier source substitutions from shifting later noise streams.

V124/V125 load16 clean target slots once and create two independent simulated
noise views; paired steps remain16 observations. The spatial trial uses one
view. Additional noise views do not add source diversity. The
[source-schedule audit](training-source-schedule-coverage.md) counts each clean
slot once and distinguishes future planned selections from actually logged draws.
The earlier [retained-target contrast audit](training-target-contrast-coverage.md)
finds faint-band content in a bounded18-step prefix; flat surfaces and soft
backgrounds can also contribute, so counts cannot replace material inspection.

## Internal training artifacts

Exact studies use their [frozen control/treatment recipes and runner](raw-spatial-training.md).
An independent new run should bind its intended manifests/catalogue, parent EMA,
encoder revision/hash, output directory and complete LR horizon. The trainer
snapshots code/config/data identities and rejects incompatible resumes.
Changed reviewed-region quotas/catalogues now reject before model construction;
the actual V133 check exposed and corrected the previous late validation.
Portable endpoints, optimizer checkpoints, retained progress snapshots and
discarded CPU/CUDA implementation checks remain distinct artifacts.

Source cleanup changes separate future manifests. Inspect original and binned
pixels before exclusion; high loss, natural defocus, grain or a source title is
not an automatic rejection rule. [Per-source loss trace](source-loss-diagnostics.md)
uses detached existing predictions without another neural forward. Originals
stay read-only; both GFX pairs/JPEGs/siblings and protected validation/test
memberships remain outside training. [Current review](current-source-loss-review.md).

## Batch-size sweep

Completed sweeps retain **batch16**. On the measured4×→2× RGB/native pipeline it
reaches30.81 native 256 patches/s; batch32 is only1.3% faster with 13.41GB versus
6.95GB peak CUDA allocation. [Actual-pipeline measurements](current-pipeline-batch-sweep.md).
The later [RAW-head sweep](raw-kernel-training-batch-sweep.md) also retains16.
These are observations on their recorded architectures/shared-machine states,
not current spatial/two-view throughput or convergence claims. Quality precedes
new speed work; the 100MP/10s inference target remains open.

Larger patches also alter admissible source coverage when preserving4×→area2
without upscaling. [Original context/corpus comparison](training-context-original4k-review.md).
A patch-size or batch-size change therefore needs a separately identified
quality experiment rather than being treated as a free throughput improvement.

## Matched corpus and augmentation pilot

The completed [V32/V34 comparison](geometry-corpus-v34-v36-review.md) measures
a+.50990 dB full 427-photo gain for4×→geometry→area2 over8×→geometry at the matched
first1,000 updates. This is the evidence for the adopted augmentation order;
the exact historic cohorts, schedules and speed observations remain in that report.

Earlier readiness claims, trial chronology and the exact previous pipeline page
are preserved in the [local-time diary](../diary/2026-10-27-08-52-27-source-schedule-coverage.md).
Original machine receipts and experiment evidence retain their bytes.

## Optional crossed-line and empty targets

The [default-off crossed-line source](crossed-line-training-data.md) replaces
part of the existing weak-texture quota with broad thin-line/empty fields.
Half are absent; compact masks also leave empty regions in positive samples.
Continuous FP32 targets use the same2x geometry/area2 path. The44-test
reader/data/regression suite and an actual selected-target optimizer update
pass. This is prepared data, not a trained-quality gain; V141's frozen source
is unchanged. [Completed V142 quality](v142-crossed-line-pilot.md) finds modest
faint/weak-band and noisy-flat spatial gains, with selected ADC-only DC bias
and coarse-noise costs; fine real mesh remains unresolved.

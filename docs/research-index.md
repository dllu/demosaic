# Archived research report index

These notes describe the research checkout through November 30, 2026. For current commands and model choices, see the [user guide](usage.md). In historical commands, use `python -m demosaic.cli` for the old `demosaic` executable.

Reviewed November 30, 2026. **Corpus 100k EMA is the general recommendation.**
Start with the [README](../README.md) for installation and inference.

## Current guidance

| Task | Start here |
| --- | --- |
| Choose a model or understand version numbers | [Model choices](current-model.md) |
| Run inference, set noise priors or export | [Usage](usage.md), [native region export](sensor-roi.md), [TIFF highlight headroom](v120-linear-headroom.md), [partial sensor clipping](partial-clipping.md), [neutral highlights for exposure edits](neutral-highlights.md), [ADC-only Bayer detail](adc-detail.md), [clipped-tile DINO and fused CUDA inverse](clipped-context.md), [DNG/JPEG](dng-export.md), [DNG highlight editing](dng-headroom.md), [hot pixels](hot-pixel-clusters.md) |
| Recover fine cab mesh and reduce smooth-field shading | [Corpus 100k scene detail, full-frame command and native comparisons](scene-detail.md) |
| Run faster 102 MP inference on GB10 | [Complete 100k native GB10 profile, timing and photo quality](native-corpus-budget.md), [Native nine-block Corpus retraining](native-corpus-100k.md), [residual grain and faint detail](native-corpus-grain.md), [bounded recovery of fine mesh](native-corpus-mesh.md), [tile seams and additional 100 MP cameras](native-corpus-deployment.md), [Output precision and clipped 102 MP photos](native-output-precision.md), [Packed students, FP8 and CUDA scene screening](packed-unfolded-review.md), [Fast 16-bit TIFFs, batch export and native quality costs](fast-scene-102.md), [Native neural timing, CPU use and output checks](gb10-tile-readback.md), [Adaptive DINO preview speed and quality](gb10-adaptive-preview.md), [Fused Malvar interpolation and full-frame timing](gb10-malvar.md), [Compact Bayer input assembly, speed and memory](gb10-bayer-inputs.md), [FP16 encoder speed, fixed panels and native quality](gb10-encoder-precision.md), [RAW loading and 16-bit export](gb10-export.md), [1152-pixel tiles, photo quality and peak memory](gb10-tile-geometry.md), [V120 and Corpus 100k TensorRT setup, timing and quality](v120-tensorrt.md), [Fused FP32 input and output convolutions](drunet-output-speed.md), [V120 FP16 and highlight guard](v120-guarded-precision.md), [FP16 batch size and memory](corpus100k-fp16-batch.md), [FP16 tile settings and TensorRT quality](corpus100k-fp16-throughput.md), [Compiled DINO and paired restore timing](corpus100k-trt-dino.md), [Tile overlap at fixed context size](corpus100k-overlap.md), [Local 50k saturation guard](local50000-guarded-precision.md), [Fast checkpoint loading](corpus100k-faster-inference.md), [FP16 versus IEEE FP32](corpus100k-mixed-precision.md), [Full-frame CUDA transport](corpus100k-device-tiles.md), [FP16 cuDNN search](corpus100k-cudnn-fp16.md), [Paired TensorRT kernel timing](corpus100k-trt-tactics.md) |
| Compare completed broad scores | [PSNR history](performance-history.md), [V120](v120-v121-primary.md), [V131](v131-broad-primary.md), [Corpus 20k](full-corpus-control20k-primary.md), [Corpus 100k](full-corpus-long100k.md#broader-evaluation), [Mixed-optics photos and cameras](local-optical-mixture-1024.md#fixed-photo-panel), [Regional weak-wire photos and cameras](local-regional-wire-1024.md#fixed-photo-panel), [Continuing-wire cameras](local-continuing-wire.md#fixed-camera-panels), [Signed wire photos and cameras](local-wire-response.md#fixed-photo-panel), [Repeat and gap continuation cameras](local-redraw-stability.md#fixed-camera-panels), [Scene 50k and paired continuation photos and cameras](scene-50000-cameras.md), [Matched scene 12k cameras](expanded-scene-12000-cameras.md), [Near-ADC cameras](near-adc-bridge-cameras.md) |
| Understand camera evidence and its gaps | [Real-camera overview](real-camera-quality.md), [GFX100S dark sweep and shot-noise crossover](gfx100s-30s-dark-sweep.md) |
| Find active work and completed research outcomes | [Experiment index](experiments.md), [research priorities](research.md) |
| Understand the code and training data | [Architecture](architecture.md), [training pipeline](training-pipeline.md), [source review](current-source-loss-review.md) |
| Evaluate or publish a result | [Evaluation](evaluation.md), [documentation maintenance](documentation-maintenance.md) |
| Find files, caches and historical decisions | [Storage](storage.md), [diary](../diary/index.md) |

## Visual evidence

| Gallery/report | Actual coverage |
| --- | --- |
| [V120 primary crops and full-frame GFX](v120-v121-primary.md) | V120 parent, native synthetic GT and independent real references |
| [V131 endpoint](v131-endpoint-quality.md), [V132 endpoint](v132-endpoint-quality.md) | Completed 20k models; gains, regressions and both GFX families |
| [Main GFX scene](gfx-qualitative.md) | Links to current reviews plus checkpoint-specific historical gallery |
| [Fine green fence](gfx-green-mesh.md) | Links to latest fine/color studies plus historical gallery; separate ISO100 reference, not GT |
| [Q2/Sony/GFX50R](cross-camera-qualitative.md) | V120, Corpus, V131/V132 and historical controls. Both RawNIND variants, six native regions and two full-frame export profiles. No clean reference |
| [Material-detail gallery](heldout-detail.md) | Historical V112 and earlier comparisons; newer model reports linked at the top |
| [RawNIND variants](rawnind-variants.md) | Released-comparator definitions and historical matched studies |

## Detailed reviews and history

[Weak-detail literature](weak-detail-literature-2026-11.md) ·
[Global context and production review](weak-detail-global-context-production-review-2026-11-16.md) ·
[Training scale review](training-scale-pipeline-review-2026-11-17.md) ·
[Weak-wire sensitivity to optical blur](sensor-optical-transfer.md) ·
[Local Bayer evidence with exterior phase](optical-raw-evidence.md) ·
[Exterior phase transfer and ring-guided restoration](local-exterior-phase-transfer.md).
[Wide RAW fits with local support checks](local-center-guard.md) ·
[Combined broad and central RAW checks](local-nested-support.md) ·
[Ring phase prior for weak Bayer detail](local-bayer-presence.md) ·
[Separate fit for the weaker Bayer direction](local-conditional-posterior.md) ·
[Local support for the weak Bayer correction](local-weak-support.md) ·
[Exterior phase to check weak Bayer detail](local-phase-extent.md) ·
[Curved weak phase transport](local-curved-phase-transport.md) ·
[Recovering weak contrast under a separate phase check](local-weak-contrast.md) ·
[Nearby RAW phase when the distant check fails](local-near-phase.md) ·
[Independent Bayer phase when wire rank is ambiguous](local-unranked-phase.md) ·
[Replicated Bayer phase within each station](local-replicated-phase.md) ·
[Cab Bayer evidence and masked internal phase](local-internal-phase.md) ·
[Local wire checks for a junction sideband](local-junction-support.md) ·
[Red and blue evidence for junctions](cfa-junction-phase.md) ·
[Measured weak-wire amplitude](detail-phase-amplitude.md) ·
[Multiple wide Bayer nominations](detail-phase-shortlist.md) ·
[Validated wide Bayer nominations](detail-crossfit-phase.md) ·
[Wider Bayer frequency nomination](detail-wide-phase.md) ·
[Reserved Bayer phase for weak-wire routing](detail-phase-routing.md) ·
[Shared-target and continuing-wire gains](detail-shared-oracle.md) ·
[Weak-wire gain training](detail-wire-gate.md) ·
[Weak-wire proposal headroom](detail-directional-proposal.md) ·
[Bayer routing across contrast levels](detail-regime-router.md) ·
[Weak-detail training across redraws](detail-redraw-gate.md) ·
[Direct weak-detail response training](direct-detail-response.md) ·
[Trained exterior scene gates](scene-detail-selector.md) ·
[Context-conditioned detail retention](context-conditioned-detail.md) ·
[Regional junction refit](junction-regional-refit.md) ·
[Color evidence for connected gaps](cfa-gap-support.md) ·
[Connected gap support](junction-occlusion.md) ·
[Independent phase selection](adaptive-junction-phase.md) ·
[Spatial junction phase](spatial-junction-phase.md) ·
[Learned Bayer gains](local-bayer-gain.md) ·
[Spatially varying Bayer carrier phase](local-carrier-envelope.md) ·
[Pooled Bayer phase](local-pooled-carrier.md) ·
[Noise-weighted Bayer color validation](cfa-predictive-covariance.md).

Implementation reports: [whole-scene context](whole-scene-context-next-test.md),
[expanded scene corpus](expanded-scene-corpus.md) ·
[full-epoch scene context continuation](scene-full-epoch.md) ·
[matched 20k exact-target and GFX reviews](scene-full-epoch-20k.md) ·
[matched 25k exact-photo and standing GFX reviews](scene-full-epoch-25k.md) ·
[matched 30k exact-photo and standing GFX reviews](scene-full-epoch-30k.md) ·
[matched 35k exact-photo and standing GFX reviews](scene-full-epoch-35k.md) ·
[matched 40k exact-photo and standing GFX reviews](scene-full-epoch-40k.md) ·
[directional weak-wire gap supervision](directional-gap-training.md) ·
[competing-wave validation and donor nomination](competing-wave-validation.md) ·
[wider Bayer neighborhoods](wide-bayer-neighborhood.md) ·
[adaptive Bayer blending](bayer-phase-shrinkage.md) ·
[disjoint exterior Bayer phase](bayer-phase-quadrature.md) ·
[distant Bayer phase gating](bayer-distant-phase-gate.md) ·
[64-pixel Bayer carrier fitting](bayer-carrier-scale.md) ·
[shared Bayer phase geometry](bayer-shared-phase.md) ·
[exterior Bayer bend estimation](bayer-exterior-bend.md) ·
[bend-aligned donor spectra](bayer-warped-spacing.md) ·
[cross-green carrier agreement](bayer-cross-evidence.md) ·
[closer disjoint Bayer donors](bayer-near-donors.md) ·
[phase-aware local gap checks](bayer-local-deficit.md) ·
[locally measured phase rotation](bayer-local-phase-transfer.md) ·
[missing-signal phase and single-direction donors](bayer-phase-residual.md) ·
[checked single-direction delivery](bayer-single-direction.md) ·
[exterior RAW texture covariance](scene-raw-covariance.md) ·
[local amplitude checks and crop API replay](bayer-amplitude-envelope.md) ·
[localized contrast training preflight](scene-local-contrast-training.md) ·
[matched localized contrast training and 64-photo evaluation](scene-local-contrast-2400.md) ·
[full and dense regional scene context](scene-regional-context.md) ·
[Bayer-gated regional damping and true wire gaps](scene-mixture-wire-gaps.md) ·
[Phase-aligned green recovery and matched 47.5k checkpoints](green-covariance-refit.md) ·
[Corpus/local frequency mixture](local-band-mixture.md) ·
[Local-only 50k completion and scoped review](local-50000-scoped.md) ·
[Matched 50k native review](scene-50000-native.md) ·
[Matched 50k distant-context review](scene-50000-controlled.md) ·
[Aligned-context difference](aligned-context-delta.md) ·
[Paired local continuation](local-paired-continuation.md) ·
[Mean versus individual redraw loss](local-redraw-average.md) ·
[Repeat and gap losses](local-redraw-stability.md) ·
[Signed wire supervision](local-wire-response.md) ·
[Continuing-wire supervision](local-continuing-wire.md) ·
[regional weak-wire training from Local 50k](local-regional-wire.md) ·
[completed regional wire review](local-regional-wire-1024.md) ·
[matched 512-update review](local-regional-wire-512.md) ·
[matched 128-update review](local-regional-wire-128.md) ·
[shared-trunk gradient audit](local-regional-wire-gradient-audit.md) ·
[factored luminance correction](local-factored-wire.md) ·
[separate phase and support](local-wire-gate-support.md) ·
[exterior RAW wire verification](wire-exterior-verification.md) ·
[held-out wire-frequency refinement and left cab donors](wire-frequency-refinement.md) ·
[directional support for interrupted weak wires](wire-segment-support.md) ·
[measuring missing contrast along weak wires](wire-regional-amplitude.md) ·
[whole-image preview sampling and output-band comparison](scene-preview-scale.md) ·
[paired fine luminance and flat support](paired-luminance-detail.md) ·
[exact orientation averaging](paired-head-symmetry.md) ·
[independent-repeat training](paired-repeat-stability.md) ·
[repeat training at fixed correction strength](paired-shape-stability.md) ·
[parent feedback in the paired correction](paired-feedback-paths.md) ·
[quiet-region smoothing with a separate detail lift](paired-flat-companion.md) ·
[weak edges and independent-exposure supervision](weak-edge-distill.md) ·
[whole-image RAW spectral priors](scene-spectrum-detail.md) ·
[whole-photo patch covariance](scene-patch-covariance.md) ·
[patch covariance on separate Bayer donors](scene-patch-crossfit.md) ·
[wider Bayer windows and a separate low band](scene-patch-width.md) ·
[dense nearby Bayer donors](scene-dense-atlas.md) ·
[phase-paired donor power](scene-phase-power.md) ·
[query phase consensus and off-grid transfer](scene-query-consensus.md) ·
[shifted Fourier grids and independent off-grid confirmation](scene-staggered-phase.md) ·
[joint support across neighboring Fourier bins](scene-coherent-fourier.md) ·
[nearby RAW phase at matched natural error](scene-phase-neighbors.md) ·
[pooled center and neighboring phase](scene-pooled-phase.md) ·
[learned spectral corrections](learned-spectral-detail.md) ·
[exact gap supervision and Bayer witnesses](learned-spectral-gaps.md) ·
[between-bin Bayer phase refinement](subbin-spectral-witness.md) ·
[indexed Fourier extraction and reciprocal Bayer checks](compact-spectral-witness.md) ·
[Bayer phase on the quieter local 20k model](quiet-parent-phase.md) ·
[local RAW activity gates and flat error](phase-activity.md) ·
[reserved Bayer waveform checks against strong edges](phase-edge-validation.md) ·
[learned mixtures of local power and edge evidence](phase-correction-mixture.md) ·
[within-window localization and directional gap attribution](local-phase-envelope.md) ·
[whole-image RAW strength prior](context-strength.md) ·
[native Bayer green innovation](green-phase-innovation.md) ·
[separated Bayer green aliases](quincunx-green.md) ·
[local RAW support and exterior phase](green-gap-validation.md) ·
[narrow exterior RAW peaks](donor-peak-prominence.md) ·
[reserved Bayer query search](query-bayer-reserve.md) ·
[sensor-anchored Bayer placements](query-frequency-consensus.md) ·
[exterior-frequency wire colour](query-exterior-colour.md) ·
[wire colour with reserved Bayer samples](query-signed-colour.md) ·
[neighboring Bayer evidence for locating wire gaps](query-gap-shoulders.md) ·
[shared Bayer waveform for wire gaps](query-shared-gap.md) ·
[per-direction wire shape from automatic Bayer frequencies](query-shape-routing.md) ·
[checked donor wire shape](query-donor-bandlimit.md) ·
[exterior donor fallback with checked bands](query-donor-composition.md) ·
[checked Bayer harmonics at fence crossings](query-checked-junctions.md) ·
[three-quarter weak amplitude](query-local-gap.md) ·
[exterior bent-phase witness](query-exterior-witness.md) ·
[scene-contour Bayer aggregation](query-contour-support.md) ·
[local weak-carrier support](query-phase-support.md) ·
[checked Bayer curvature](query-phase-curvature.md) ·
[shared-readout noise and CFA validation](withheld-row-noise.md) ·
[distant RAW row references](distant-row-reference.md) ·
[measured RAW donors for natural weak detail](natural-raw-donor-evidence.md) ·
[mesh contrast over changing backgrounds](mesh-background-transmission.md) ·
[expanded scene local-only endpoint](expanded-scene-local12k.md) ·
[expanded scene spatial endpoint](expanded-scene-spatial12k.md) ·
[64-photo noise and repeat analysis](full-corpus-faint-noise.md) ·
[distant wire and gap intervention](scene-wire-gap.md) ·
[isolated RAW line support](isolated-raw-line.md) ·
[multiple RAW line guides](multiple-raw-line-guides.md) ·
[longer local line support](weak-line-pooled-evidence.md) ·
[joint mesh phase](joint-mesh-phase.md) ·
[localized RAW donors for the fine mesh](local-donor-mesh.md) ·
[crop-placement stability and optional mesh inference](local-mesh-stability.md) ·
[donor perspective and short support for mesh gaps](local-mesh-projective.md) ·
[audited adaptive gap support](local-mesh-gap-support.md) ·
[distributed Bayer gap audit](local-mesh-distributed-audit.md) ·
[adjacent donors and exterior phase](donor-phase-transport.md) ·
[smooth RAW support and intensity steps](smooth-mesh-support.md) ·
[continuous wires across contrast steps](mesh-step-continuity.md) ·
[foreground-edge fits for false weak wires](mesh-refined-edge.md) ·
[finite RAW wire support](mesh-shrunk-footprint.md) ·
[pooled Bayer gap evidence](mesh-pooled-gap-evidence.md) ·
[averaged gap nominations](mesh-averaged-gap.md) ·
[tapered gap strength](mesh-tapered-strength.md) ·
[off-grid gap refinement](mesh-refined-footprint.md) ·
[curvature and smooth wire contrast](mesh-gap-information.md) ·
[signed tint from nearby RAW](mesh-donor-tint.md) ·
[matched2k native review](whole-scene-context-native-review.md) ·
[completed64-source/intervention study](whole-scene-context-development64.md) ·
[completed camera panels](whole-scene-context-camera-review.md) ·
[primary benchmark admission](whole-scene-context-primary-admission.md) ·
[full-corpus scaling](full-corpus-scaling.md) ·
[completed20k corpus review](full-corpus-control20k-review.md) ·
[long-schedule 20k native review](full-corpus-long20k-native.md) ·
[long-schedule 50k native review](full-corpus-long50k-native.md) ·
[long-schedule 86k native review](full-corpus-long86k-native.md) ·
[full-corpus 100k training and native review](full-corpus-long100k.md) ·
[full-corpus 100k fixed-photo fine-band audit](full-corpus-long100k-weak-band.md) ·
[86k ADC corrections and noise sweep](full-corpus-long86k-adc.md) ·
[near-ADC residual and conditioning checks](noisy-cfa-residual.md) ·
[coarse intermediate-noise color](coarse-adc-color.md) ·
[matched noise-range training](near-adc-bridge-training.md) ·
[completed20k camera panels](full-corpus-control20k-camera-review.md) ·
[disjoint RAW direction guides](scene-wave-guides.md) ·
[phase profiles fitted from query RAW](guided-phase-profiles.md) ·
[discovery-only phase-fit shrinkage](guided-phase-fit-shrinkage.md) ·
[pooled RAW support under a quiet-error budget](fold-support-pooling.md) ·
[agreement between fitted RAW profiles](phase-profile-agreement.md) ·
[testing longer repeats in donor RAW](donor-subharmonics.md) ·
[oriented footprints for RAW validation](oriented-raw-support.md) ·
[joint Bayer phase-profile evidence](joint-phase-profile-support.md) ·
[donor-selected waveform harmonics](donor-phase-support.md) ·
[refitting RAW after held-out validation](phase-refit-delivery.md) ·
[fresh-geometry weighted refit test](fresh-phase-refit.md) ·
[bounded guide-error and recentering test](phase-guide-recenter.md) ·
[strong-edge exclusions for guide selection](phase-guide-edge-guard.md) ·
[shared waveform with signed Bayer amplitudes](shared-phase-shape.md) ·
[waveform shape from a disjoint RAW patch](donor-waveform.md) ·
[same-side RAW validation at strong edges](phase-edge-side.md) ·
[bright-side cross-edge evidence on fresh geometries](asymmetric-phase-evidence.md) ·
[RAW cross-check for donor frequency moves](phase-guide-crosscheck.md) ·
[RAW phase with changing wire geometry](phase-drift.md) ·
[measured phase geometry from a disjoint RAW donor](donor-phase-geometry.md) ·
[phase geometry fitted across opposing RAW donors](bracket-phase-geometry.md) ·
[screened search for RAW donor patches](search-donor-geometry.md) ·
[whole-frame scene context for donor selection](screened-scene-donors.md) ·
[appearance-first donor ranking and curved-wire recovery](affinity-first-donors.md) ·
[localized donor validation beside rails](localized-donor-validation.md) ·
[whole-frame ranking of localized RAW windows](scene-window-donors.md) ·
[whole-frame graph routes for RAW donor ranking](scene-geodesic-donors.md) ·
[query validation and two-boundary rail fits](query-rail-background.md) ·
[phase averages inside fitted surfaces](surface-phase-aggregation.md) ·
[signed local bounds for phase averaging](local-phase-bounds.md) ·
[curved boundaries for RAW validation](flexible-query-edges.md) ·
[nested screening for curved query boundaries](screened-query-edges.md) ·
[cross-color RAW validation for screened refits](cross-colour-refit.md) ·
[finite wire support beside rails](wire-envelopes.md) ·
[wire footprints from reserved RAW](reserved-wire-footprint.md) ·
[wire footprints with whole-image guide proposals](scene-wire-footprint.md) ·
[wider donor frequency banks](donor-frequency-bank.md) ·
[shared perspective for two wire directions](shared-projective-phase.md) ·
[narrow wire profiles inside measured footprints](finite-wire-profiles.md) ·
[companion frequency search inside a measured footprint](localized-guide-frequency.md) ·
[A-only innovation validation and native comparison](parent-innovation-validation.md) ·
[near and distant whole-scene context intervention](scene-context-extent.md) ·
[scene-conditioned RAW spectral gain](scene-spectral-detail.md) ·
[held-out gain calibration and proposal headroom](scene-spectral-gain-headroom.md) ·
[CUDA local-primary replay](local-primary-cuda-probe.md) ·
[complete588-color review](full-corpus-control20k-color-review.md) ·
[calibrated ADC-bin diagnostic](adc-bin-consistency.md) ·
[427-photo faint ADC comparison](full427-faint-adc.md) ·
[historical10k midpoint](full-corpus-control10k-review.md) ·
[execution/raw-EMA follow-up](training-execution-quality.md) ·
[qualified endpoint benchmark](full-corpus-primary-admission.md) ·
[CPU checkpoint recovery](full-corpus-checkpoint-cpu-recovery.md).

Individual experiment reports are evidence snapshots, not automatically current
recommendations. The [pre-cleanup entry points](history/before-2026-11-17-cleanup/README.md),
[archived research catalogue](history/before-2026-11-17-cleanup/research.md) and
[earlier experiment index](history/experiments-through-v200.md) preserve the long
history. Machine receipts and original comparison pixels remain unchanged.

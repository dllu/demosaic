# PSNR history

Corpus 100k is the working quality reference, with 37.24747 dB photographic PSNR and 54.33708/53.97826 dB known/unseen measured-CFA PSNR. Its photographic change from V43 is +2.35 dB. Training histories differ; current strengths, tradeoffs and native comparisons are in the [model guide](current-model.md). A version names an experiment, not a training step.

**Coverage reviewed January 1, 2027.** [Noise28](results/native-nafnet-noise28-012000/report.md) changes full427 by −0.001 dB and known/unseen cameras by +0.011/+0.022 dB versus General28 at 12k. [Pairs28](results/native-nafnet-pairs28-012000/report.md) changes full427 by −0.002 dB and known/unseen cameras by +0.033/+0.014 dB versus General28 at 12k. [Anchor28](results/native-nafnet-anchor28-012000/report.md) gains 0.012 dB on full427 and 0.009 dB on ordinary noise over General28 at 12k. The changes on the known and unseen camera panels are +0.033 and −0.005 dB. [General4](results/native-nafnet-general4-012000/report.md) trails Quality by 0.204 dB over 427 photos. [General28 and Gentle28 at 6k and 9k](results/nafnet-refinement/report.md#compare-saved-weights) are intermediate EMAs from their 12k schedules. Both score best at 6k on all seven conditions combined and on both camera panels. [Gentle28 at 12k](results/native-nafnet-gentle28-012000/report.md) gains 0.015 dB on full427, 0.007 on ordinary noise and 0.041 / 0.075 on known / unseen cameras over General28. Shadow and ISO 12800 scores move less than 0.001 dB. [General28](results/native-nafnet-general28-012000/report.md) gains 0.037 dB on full427 over Generalbase and 0.030 dB on ordinary noise. It loses 0.044 dB on known cameras and gains 0.011 dB on unseen cameras. [Generalbase](results/native-nafnet-generalbase-012000/report.md) and [Innovation](results/native-nafnet-innovation-012000/report.md) gain 0.066 and 0.067 dB on full427 over Multiscale. They still trail Quality by 0.087 and 0.085 dB on ordinary noise. [Multiscale](results/native-nafnet-multiscale-012000/report.md) gains 0.0076 dB on full427 against FiLM and loses 0.096 and 0.125 dB on known and unseen cameras. [Balance](results/native-nafnet-balance-012000/report.md) and [FiLM](results/native-nafnet-film-012000/report.md) trail Quality by 0.130 dB on ordinary photos. Both trail Fade on all three panels. [Fade](results/native-nafnet-fade-012000/report.md) at 12k loses 0.0335 dB on photos versus Envelope while gaining 0.037 and 0.030 dB on known and unseen cameras. [Compact](results/native-nafnet-compact-012000/report.md), [Bands](results/native-nafnet-bands-012000/report.md), [Locality](results/native-nafnet-locality-012000/report.md) and [Envelope](results/native-nafnet-envelope-012000/report.md) at 12k beat Quality by 0.150–0.153 dB across seven photo conditions. All four trail Quality on ordinary noise and the two camera panels. The [18-block student at 84k](results/native-nafnet-detail-student-084000/report.md) trails its Directional parent by 1.010 dB on photos, 0.147 dB on known cameras and 0.091 dB on unseen cameras. [Detail 72k](results/native-nafnet-detail-072000/report.md) and [Directional 24k](results/native-nafnet-directional-024000/report.md) match on all three panels with zero lens prior. Both gain 0.002 dB on photos and lose 0.060 and 0.192 dB on known and unseen cameras relative to the original Stage 2. The [Quality 2 policy](results/quality2-preview/report.md) has no full-panel entry. Both [Stage 1B](results/native-nafnet-warm-corpus-v2-240000/report.md) and [Stage 2](results/native-nafnet-corpus-v2-optics-024000/report.md) completed all three panels. Their zero-prior scores match because Stage 2 changes only the optical readout. The [completed 80k NAFNet](results/native-nafnet-warm-080000/report.md) has all three primary panels. The [native backbone comparison](comparisons/unified-frame/native-bakeoff-triage.md) includes full 427-photo, known-camera and unseen-camera results for warm NAFNet and its asinh control at 2k, both NAF-X depths at 2k, and the one-block warm NAF-X at 10k. Intermediate development-subset measurements are reported separately. The rank-four backbone transfer, narrow-channel decoder, crossed Bayer continuation, two internal exposure fits, completed 32k PSF continuation, independent complex texture fit, covariance-projected filters, 24k camera and optical-teacher continuations, photographic phase training, woven material at 16k, the fitted decoder layers, circular-pupil decoder, independent teacher 12k, 16k crossed photographic exposures, full optical continuation, fitted directional decoder, 12k mean-radiance and 18k packed spatial teacher, both matched material fits, the fitted optical decoder, 12k woven training, higher decoder learning rate, crossed photographic exposures and 28k camera-source continuation have full 427-photo and known/unseen camera scores. [Joint PSF output, orientation and V7 teachers, camera weight averaging and camera continuations](comparisons/unified-frame/optical-teacher-controls.md) have independently measured full-photo and camera panels. [Paired sharp targets, calibrated blind lens presence and 16k camera-source training](comparisons/unified-frame/sensor-training-controls.md) have completed the 427-photo and known/unseen-camera panels. [Independent readouts, block color, blind optics, the packed camera anchor and the 12k sensor continuation](comparisons/unified-frame/sensor-training-controls.md) have measured photo and known/unseen camera scores. [Continuous sensor noise and calibrated optical teaching](comparisons/unified-frame/sensor-training-controls.md) cover the two 8k controls, their 10k continuation and the explicit 8.8k edge-profile fit. [Repeat exposures, subpixel translations and fitted optical conditioning](comparisons/unified-frame/photo-variance-phase.md) include all three primary panels, 512-photo SNR and both native fence comparisons. [Noise-normalized risk, camera-source sampling and photographed materials](comparisons/unified-frame/source-sampling.md) include all three primary panels, independent SNR and both native fence comparisons. [Longer paired-optics training, read likelihood and optical conditioning](comparisons/unified-frame/camera-trajectory.md) have full photo, camera, six-repeat SNR and fixed native comparisons. The [green-reference, occluded-material, balanced-gradient and packed proximal endpoints](comparisons/unified-frame/training-controls.md) have the full photo and camera panels, six-repeat SNR and both native fence reviews. The [paired lens, color-risk and 15k packed sensor models](comparisons/unified-frame/paired-optics.md) have complete photo and known/unseen camera panels, independent SNR and fixed native reviews. The [7k calibrated camera projection](comparisons/unified-frame/read-likelihood.md) has full photo and camera panels. The [wide spectral input, learned detector update and camera-projection endpoints](comparisons/unified-frame/carrier-and-proximal.md) have full photo and measured-camera panels, independent SNR and native image comparisons. The [native attention warm start](comparisons/unified-frame/native-attention.md) and its matched camera-noise trajectory both have full photo and measured-camera panels. The [7,500-update packed sensor control](comparisons/unified-frame/native-sensor.md) has full photo and measured-camera panels from training its restoration trunk from scratch. Both 64,000-update sensor-frame networks have photo and camera panels, independent SNR and native controls. The [window-attention model](comparisons/unified-frame/README.md) and [green cross-spectrum model](comparisons/unified-frame/spectrum.md) share training through update 33,000. The [finite-material training comparison](comparisons/unified-frame/factorial.md) includes the fixed photo and camera panels for the trained endpoint and both matched trajectory controls. Six preceding [DRUNet-scale signed-GAT endpoints](comparisons/unified-physics/README.md) have fixed photo and measured camera panels with internally estimated CA and blur. The separate [paired lens fit](results/unified-lens-pairs-v1/README.md) has optical and native evaluations only. Both [single-view optical inverse endpoints](comparisons/ca-optical-inverse/README.md) have all three primary panels. They compare a trained optical readout and a jointly tuned photographic decoder. Four trained [texture-support models](comparisons/spectral-support/README.md) and their [boundary-aware composition](comparisons/spectral-boundary/README.md) include fixed photo and camera scores, repeat-exposure SNR and texture-boundary controls. The four earlier trained [Spectral CA endpoints and their measured-color inference comparison](comparisons/spectral-ca/README.md) have all three standard panels and separate calibrated optics and wire measurements. The [standalone Direct CA model](comparisons/direct-ca/README.md) has all three standard panels at zero supplied CA, alongside separate calibrated optical tests. Corpus 20k and Corpus 100k have completed the fixed photo and both camera panels. The [packed-Bayer research models](packed-unfolded-review.md) also have all three panels. The [native nine-block Corpus checkpoints](native-corpus-100k.md) have fixed photo and camera measurements at 1,000, 5,000, 18,000, 50,000 and 100,000 updates. Corpus 100k gains 0.20739 dB on the 427-photo panel over V120, with a 0.03046 dB unseen-camera loss. [Corpus 20k](full-corpus-control20k-primary.md) · [Corpus 100k](full-corpus-long100k.md#broader-evaluation). Both matched scene 12k endpoints have [completed fixed camera panels](expanded-scene-12000-cameras.md). The matched near-ADC 800-update endpoints also have [completed camera panels](near-adc-bridge-cameras.md). The matched scene 50k pair and two 512-update continuations have [completed fixed photo and camera panels](scene-50000-cameras.md). The two independent-redraw endpoints also have [completed fixed camera panels](local-redraw-average.md#fixed-camera-panels). The mean-redraw parent and three repeat and gap continuations have completed [the fixed photo panel](local-redraw-stability.md#fixed-photo-panel) and [both camera panels](local-redraw-stability.md#fixed-camera-panels). The three signed wire continuations have completed [the fixed photo panel](local-wire-response.md#fixed-photo-panel) and [both camera panels](local-wire-response.md#fixed-camera-panels). The continuing-wire trial has [completed fixed camera panels](local-continuing-wire.md#fixed-camera-panels). Both regional weak-wire endpoints have completed [the fixed photo panel](local-regional-wire-1024.md#fixed-photo-panel) and [both camera panels](local-regional-wire-1024.md#fixed-camera-panels). The mixed-optics arm has completed [the fixed photo panel](local-optical-mixture-1024.md#fixed-photo-panel) and [both camera panels](local-optical-mixture-1024.md#fixed-camera-panels). The V131 point uses the independent CPU-to-CPU audit: photo 37.08008 dB, known/unseen CFA 54.31993/53.96491 dB. Its photo gain has unseen-camera and ADC-color costs; see the [broad review](v131-broad-primary.md). V132 has only a targeted endpoint review, and V198/V200 and later detail components use different panels. They do not have comparable full427 points here. The opt-in V131 ADC-only repair is not a second all-condition point. The [previous chart and registry](history/before-2026-11-17-cleanup/performance-history.md) are preserved.

![PSNR versus model version](images/version-PSNR-history.png)

Selected fixed primary endpoints, chosen by study scope, never by highest score. Each plotted metric has a completed primary panel; pending metrics remain blank. Version numbers are experiment labels; architectures, data, initialization, training budgets and recorded compute precision differ. This is descriptive history, not a controlled ranking or training curve. Missing versions lack a selected comparable primary report here.

Completed camera panels with pending full-photo results: [Local-only 12k](expanded-scene-12000-cameras.md), [Spatial 12k](expanded-scene-12000-cameras.md), [Noise control 800](near-adc-bridge-cameras.md), [Near-ADC 800](near-adc-bridge-cameras.md), [Draw-wise +512](local-redraw-average.md), [Aligned control](local-continuing-wire.md), [Continuing wire](local-continuing-wire.md). Selected material means are not substituted for full427 scores. Camera references are measured CFA samples; independently demosaiced RGB references are not exact GT. Small camera panels have scene uncertainty. The plot describes checkpoints with unequal budgets and data; use the linked comparisons to assess particular gains and weaknesses. Dashed lines show Corpus 100k's measured means. There are 208 completed photo endpoints and 215/215 known/unseen camera endpoints. The upper panels show all evaluated families. The lower panels magnify the established RGB families, excluding V72/V73 and the packed-Bayer, Direct CA, Spectral CA and standalone signed-GAT families.

All photo points use the full fixed427-source panel, seven conditions and four CFAs. Known/unseen points balance captures within scenes, then scenes (4/5 scenes,72/90 crops). Precision, checkpoint hashes and per-source results remain in the source reports.

V98/V99 use common ADC-only inference projection; only V99 trained through it. Their original V43/V95 references retain their checkpoint policies. The [completed ADC study](v95-adc-training-quality-review.md) improves ADC color but retains positive-noise color/detail weaknesses. Study-specific statistical gates do not prevent showing progress or choosing a stronger development baseline.

| Version / endpoint | Photo sRGB | Known CFA | Unseen CFA | Report |
| --- | ---: | ---: | ---: | --- |
| V32 / step-1000 | 33.95672 | 54.22962 | 53.76552 | [Review](geometry-corpus-v34-v36-review.md) |
| V34 / step-1000 | 34.46662 | 54.24658 | 53.78664 | [Review](geometry-corpus-v34-v36-review.md) |
| V35 / step-1000 | 33.84007 | 54.25055 | 53.80858 | [Review](geometry-corpus-v34-v36-review.md) |
| V36 / step-1000 | 34.47578 | 54.24577 | 53.77059 | [Review](geometry-corpus-v34-v36-review.md) |
| V37 / step-2000 | 34.81064 | 54.22979 | 53.77653 | [Review](native-corpus-2k-review.md) |
| V39 / step-2000 | 34.78920 | 54.27380 | 53.65415 | [Review](native-corpus-2k-review.md) |
| V43 / step-2000 | 34.89934 | 54.23332 | 53.80606 | [Review](native-corpus-2k-review.md) |
| V63 / V63-control-original20k | 35.93309 | 54.20366 | 53.84298 | [Review](long-commons-v63-v64-original20k-review.md) |
| V64 / V64-expanded-original20k | 35.95907 | 54.18217 | 53.84652 | [Review](long-commons-v63-v64-original20k-review.md) |
| V68 / V68-normalization-control-original4k | 35.96596 | 54.20920 | 53.86301 | [Review](normalization-v68-v69-original4k-review.md) |
| V69 / V69-normalization-augmented-original4k | 35.98628 | 54.21955 | 53.86247 | [Review](normalization-v68-v69-original4k-review.md) |
| V72 / V72-no-dino-mixed16-quarter160000examples | 28.70933 | 49.46916 | 45.56826 | [Review](packed-isotropic-mixed16-quarter-review.md) |
| V73 / V73-dino-mixed16-quarter160000examples | 29.05806 | 49.74359 | 45.94882 | [Review](packed-isotropic-mixed16-quarter-review.md) |
| V74 / V74-first1000 | 35.94016 | 54.20562 | 53.83642 | [Review](reconstruction-objective-first1k-review.md) |
| V75 / V75-first1000 | 35.96041 | 54.27080 | 53.87060 | [Review](reconstruction-objective-first1k-review.md) |
| V76 / V76-first1000 | 35.94163 | 54.20499 | 53.84358 | [Review](camera-supervision-first1k-review.md) |
| V77 / V77-first1000 | 36.10174 | 54.17786 | 53.92456 | [Review](camera-supervision-first1k-review.md) |
| V78 / V78-original4000 | 36.21099 | 54.19247 | 53.83875 | [Review](directional-interval-original4k-review.md) |
| V79 / V79-original4000 | 36.20938 | 54.18654 | 53.83875 | [Review](directional-interval-original4k-review.md) |
| V80 / V80-original4000 | 36.21129 | 54.18538 | 53.82029 | [Review](directional-bank-original4k-review.md) |
| V81 / V81-original4000 | 36.24146 | 54.19135 | 53.83501 | [Review](directional-bank-original4k-review.md) |
| V82 / V82-original4000 | 36.24146 | 54.19135 | 53.83501 | [Review](bank-detachment-original4k-review.md) |
| V83 / V83-original4000 | 36.23795 | 54.18305 | 53.83417 | [Review](bank-detachment-original4k-review.md) |
| V84 / V84-original20000 | 36.43996 | 54.17122 | 53.92823 | [Review](native-data-original20k-review.md) |
| V85 / V85-original20000 | 36.43574 | 54.17942 | 53.93069 | [Review](native-data-original20k-review.md) |
| V86 / V86-original4000 | 36.19663 | 54.18758 | 53.89443 | [Review](training-context-original4k-review.md) |
| V87 / V87-original4000 | 36.19762 | 54.17295 | 53.90475 | [Review](training-context-original4k-review.md) |
| V88 / V88-original4000 | 36.18923 | 54.18227 | 53.89214 | [Review](spectral-original4k-review.md) |
| V89 / V89-original4000 | 36.19699 | 54.17855 | 53.89400 | [Review](spectral-original4k-review.md) |
| V90 / V90-original4000 | 36.18643 | 54.19441 | 53.88461 | [Review](late-rgb-original4k-review.md) |
| V91 / V91-original4000 | 36.18861 | 54.18871 | 53.88604 | [Review](late-rgb-original4k-review.md) |
| V92 / V92-head-only-original4000 | 35.77085 | 54.20873 | 53.49849 | [Review](late-rgb-head-only-original4k-review.md) |
| V93 / step-20000 | 35.24714 | 54.28970 | 53.70392 | [Review](v43-curated-original20k-review.md) |
| V94 / step-20000 | 35.25352 | 54.30619 | 53.62349 | [Review](v43-curated-original20k-review.md) |
| V95 / step-20000 | 35.29553 | 54.33307 | 53.76990 | [Review](v43-curated-original20k-review.md) |
| V96 / step-4000 | 35.27828 | 54.32564 | 53.76643 | [Review](v95-flat-palette-quality-review.md) |
| V97 / step-4000 | 35.28321 | 54.32529 | 53.76365 | [Review](v95-flat-palette-quality-review.md) |
| V98 / step-4000 (ADC-projected) | 35.37252 | 54.33003 | 53.73025 | [Review](v95-adc-training-quality-review.md) |
| V99 / step-4000 (ADC-projected) | 35.40133 | 54.31940 | 53.72165 | [Review](v95-adc-training-quality-review.md) |
| V100 / step-10000 | 36.47264 | 54.17846 | 53.89614 | [Review](v84-curated-quality-review.md) |
| V101 / step-10000 | 36.50347 | 54.17404 | 53.92334 | [Review](v84-curated-quality-review.md) |
| V102 / step-20000 | 36.67951 | 54.23709 | 53.97177 | [Review](v102-v103-quality-review.md) |
| V103 / step-20000 | 36.68091 | 54.22003 | 53.96410 | [Review](v102-v103-quality-review.md) |
| V104 / step-20000 | 36.80085 | 54.26606 | 53.91700 | [Review](v104-reviewed-corpus-quality.md) |
| V111 / step-20000 | 36.90367 | 54.25270 | 53.93706 | [Review](v111-v112-primary-quality.md) |
| V112 / step-20000 | 36.90238 | 54.26914 | 53.95378 | [Review](v111-v112-primary-quality.md) |
| V114 / V114-step-20000 | 36.97973 | 54.28627 | 54.00290 | [Review](v114-v115-quality.md) |
| V115 / V115-step-20000 | 36.97700 | 54.32405 | 54.00417 | [Review](v114-v115-quality.md) |
| V116 / V116-step-20000 | 36.97478 | 54.28701 | 53.99497 | [Review](v116-quality.md) |
| V117 / V117-step-20000 | 37.04408 | 54.27303 | 53.97339 | [Review](v117-v118-quality.md) |
| V118 / V118-step-20000 | 37.03982 | 54.27562 | 53.97449 | [Review](v117-v118-quality.md) |
| V119 / V119-step-20000 | 37.03831 | 54.10063 | 54.00742 | [Review](v119-quality.md) |
| V120 / V120-step-20000 | 37.04008 | 54.31272 | 54.00872 | [Review](v120-v121-primary.md) |
| V121 / V121-step-20000 | 37.04157 | 54.32184 | 53.98947 | [Review](v120-v121-primary.md) |
| V122 / step-20000 | 36.97786 | 54.32375 | 54.00030 | [Review](v122-v123-quality.md) |
| V123 / step-20000 | 37.03279 | 54.32306 | 53.97248 | [Review](v122-v123-quality.md) |
| V131 / step-20000 | 37.08008 | 54.31993 | 53.96491 | [Review](v131-broad-primary.md) |
| Corpus 20k | 37.09079 | 54.34557 | 53.96805 | [Review](full-corpus-control20k-primary.md) |
| Corpus 100k | 37.24747 | 54.33708 | 53.97826 | [Review](full-corpus-long100k.md) |
| Local-only 12k | pending | 54.30773 | 53.97866 | [Review](expanded-scene-12000-cameras.md) |
| Spatial 12k | pending | 54.28798 | 53.97485 | [Review](expanded-scene-12000-cameras.md) |
| Noise control 800 | pending | 54.32990 | 53.97661 | [Review](near-adc-bridge-cameras.md) |
| Near-ADC 800 | pending | 54.33269 | 53.97259 | [Review](near-adc-bridge-cameras.md) |
| Local 50k | 37.27953 | 54.22726 | 53.97844 | [Review](scene-50000-cameras.md) |
| Spatial 50k | 37.27886 | 54.21456 | 53.98465 | [Review](scene-50000-cameras.md) |
| Absolute +512 | 37.25435 | 54.13283 | 53.95658 | [Review](scene-50000-cameras.md) |
| Paired +512 | 37.24583 | 54.17481 | 54.03148 | [Review](scene-50000-cameras.md) |
| Draw-wise +512 | pending | 54.18249 | 54.03049 | [Review](local-redraw-average.md) |
| Mean draw +512 | 37.25003 | 54.15014 | 53.98907 | [Review](local-redraw-average.md) |
| Mean +320 | 37.24141 | 54.18081 | 53.99807 | [Review](local-redraw-stability.md) |
| Repeat +320 | 37.23465 | 54.19868 | 54.01346 | [Review](local-redraw-stability.md) |
| Gap +320 | 37.23273 | 54.20259 | 54.01114 | [Review](local-redraw-stability.md) |
| Repeat control | 37.21991 | 54.22980 | 54.00495 | [Review](local-wire-response.md) |
| Full wire band | 37.19897 | 54.22485 | 54.03753 | [Review](local-wire-response.md) |
| Aligned wire | 37.22113 | 54.24324 | 54.00481 | [Review](local-wire-response.md) |
| Aligned control | pending | 54.24247 | 54.03699 | [Review](local-continuing-wire.md) |
| Continuing wire | pending | 54.22001 | 53.90793 | [Review](local-continuing-wire.md) |
| Whole core +1024 | 37.24230 | 54.22741 | 53.99124 | [Review](local-regional-wire-1024.md) |
| Regional +1024 | 37.24266 | 54.22037 | 53.99397 | [Review](local-regional-wire-1024.md) |
| Mixed optics +1024 | 37.23284 | 54.22068 | 53.97366 | [Review](local-optical-mixture-1024.md) |
| Packed 2k | 29.46886 | 50.27551 | 49.30978 | [Review](packed-unfolded-review.md) |
| Packed QAT +6k | 29.59109 | 50.30786 | 49.30419 | [Review](packed-unfolded-review.md) |
| Packed multiscale +12k | 30.70358 | 51.89945 | 52.17654 | [Review](packed-unfolded-review.md) |
| Packed QAT + flow | 29.44461 | 49.86032 | 48.98588 | [Review](packed-unfolded-review.md) |
| Native Corpus 1k | 34.69488 | 53.82859 | 53.29551 | [Review](native-corpus-100k.md) |
| Native Corpus 5k | 35.47198 | 54.00030 | 53.50580 | [Review](native-corpus-100k.md) |
| Native Corpus 18k | 35.93971 | 53.97367 | 53.64565 | [Review](native-corpus-100k.md) |
| Native Corpus 50k | 36.39820 | 54.11348 | 53.82811 | [Review](native-corpus-100k.md) |
| Native Corpus 100k | 36.63286 | 54.12552 | 53.91950 | [Review](native-corpus-100k.md) |
| Direct CA | 33.29218 | 52.77421 | 51.81313 | [Review](comparisons/direct-ca/README.md) |
| Spectral first | 34.54763 | 53.24631 | 52.65420 | [Review](comparisons/spectral-ca/README.md) |
| Spectral detail | 36.27523 | 53.60668 | 52.86215 | [Review](comparisons/spectral-ca/README.md) |
| Spectral balanced | 36.58347 | 54.16795 | 53.79503 | [Review](comparisons/spectral-ca/README.md) |
| Spectral radiance | 37.02393 | 54.19777 | 53.75313 | [Review](comparisons/spectral-ca/README.md) |
| Spectral measured color | 37.09369 | 54.19435 | 53.76663 | [Review](comparisons/spectral-ca/README.md) |
| Spectral local support | 37.24622 | 54.32157 | 53.93343 | [Review](comparisons/spectral-support/README.md) |
| Spectral spatial support | 37.37934 | 54.35599 | 53.99014 | [Review](comparisons/spectral-support/README.md) |
| Spectral directional risk | 37.24070 | 54.27371 | 53.95236 | [Review](comparisons/spectral-support/README.md) |
| Spectral chromatic support | 37.37929 | 54.35157 | 53.98850 | [Review](comparisons/spectral-support/README.md) |
| Spectral boundary support | 37.38029 | 54.34998 | 53.98737 | [Review](comparisons/spectral-boundary/README.md) |
| Single-view optical inverse | 37.24526 | 54.32277 | 53.95727 | [Review](comparisons/ca-optical-inverse/README.md) |
| Joint optical decoder | 37.24478 | 54.33634 | 53.90858 | [Review](comparisons/ca-optical-inverse/README.md) |
| Sensor-frame unified DRUNet | 36.80528 | 53.13188 | 52.83169 | [Review](comparisons/unified-frame/README.md) |
| Green cross-spectrum bottleneck | 36.78748 | 53.01290 | 52.83812 | [Review](comparisons/unified-frame/spectrum.md) |
| Unified finite material states | 36.48966 | 53.32711 | 52.95825 | [Review](comparisons/unified-frame/factorial.md) |
| Unified physics DRUNet | 30.02747 | 49.63159 | 50.96570 | [Review](comparisons/unified-physics/README.md) |
| Unified physical materials | 33.33201 | 49.16125 | 47.90958 | [Review](comparisons/unified-physics/README.md) |
| Unified calibrated DRUNet | 35.59589 | 53.14077 | 51.88925 | [Review](comparisons/unified-physics/README.md) |
| Unified wide-context DRUNet | 36.11064 | 53.70227 | 52.95975 | [Review](comparisons/unified-physics/README.md) |
| Unified Bayer-geometry DRUNet | 35.53981 | 53.90770 | 53.25637 | [Review](comparisons/unified-physics/README.md) |
| Unified independent sensor repeats | 35.51808 | 53.73696 | 53.49246 | [Review](comparisons/unified-physics/README.md) |
| Higher decoder rate 12k | 37.20230 | 54.30023 | 53.79944 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Crossed photo exposures 12k | 37.25388 | 54.30662 | 53.61925 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Calibrated weight average | 37.26794 | 54.34570 | 53.89790 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Joint PSF output 12k | 37.25296 | 54.29443 | 53.54625 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| V7 optical teacher 12k | 37.25335 | 54.29433 | 53.60565 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Orientation teacher 12k | 37.25412 | 54.30026 | 53.58515 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Camera weight average | 37.26833 | 54.29086 | 53.64903 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| PSF initialization 12k | 37.25514 | 54.29964 | 53.78553 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Continuous sensor 16k | 37.26057 | 54.28313 | 53.60677 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Projected teacher 12k | 37.25645 | 54.30347 | 53.57148 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Measured PSF output 8k | 37.24329 | 54.34162 | 53.60641 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Paired sharp targets 12k | 37.25503 | 54.30034 | 53.58716 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Camera-source sampling 16k | 37.25884 | 54.31655 | 53.53987 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Calibrated lens presence 12k | 37.23610 | 54.24305 | 53.38161 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Continuous sensor 12k | 37.25596 | 54.31444 | 53.60673 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Block color 10k | 37.24738 | 54.31630 | 53.56554 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Blind optics 12k | 37.03166 | 54.18879 | 53.29660 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Independent readouts 4k | 37.22069 | 54.41577 | 53.62261 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Packed camera anchor 7.5k | 32.75604 | 53.08427 | 52.53332 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Optical teacher 8k | 37.24461 | 54.35788 | 53.57937 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Continuous sensor 8k | 37.24329 | 54.34162 | 53.60641 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Continuous sensor 10k | 37.24784 | 54.33486 | 53.57869 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Optical profiles 8.8k | 37.24329 | 54.34100 | 53.60767 | [Review](comparisons/unified-frame/sensor-training-controls.md) |
| Repeat-exposure variance 4k | 37.22306 | 54.42415 | 53.62061 | [Review](comparisons/unified-frame/photo-variance-phase.md) |
| Translated surfaces 6k | 37.23544 | 54.41436 | 53.63947 | [Review](comparisons/unified-frame/photo-variance-phase.md) |
| Fitted PSF columns 8.8k | 37.24328 | 54.34167 | 53.61235 | [Review](comparisons/unified-frame/photo-variance-phase.md) |
| Noise-normalized risk 4k | 37.22894 | 54.42286 | 53.58662 | [Review](comparisons/unified-frame/source-sampling.md) |
| Camera sampling 6k | 37.23390 | 54.40199 | 53.58133 | [Review](comparisons/unified-frame/source-sampling.md) |
| Photographic surfaces 6k | 37.23540 | 54.39738 | 53.62510 | [Review](comparisons/unified-frame/source-sampling.md) |
| Camera sampling 8k | 37.24379 | 54.36138 | 53.56687 | [Review](comparisons/unified-frame/source-sampling.md) |
| Paired lens observations 8k | 37.24203 | 54.39899 | 53.45613 | [Review](comparisons/unified-frame/camera-trajectory.md) |
| Read likelihood 2k | 37.20711 | 54.39719 | 53.77233 | [Review](comparisons/unified-frame/camera-trajectory.md) |
| Optical encoder 4k | 37.22370 | 54.42098 | 53.62641 | [Review](comparisons/unified-frame/camera-trajectory.md) |
| Green-reference attention 8k | 36.85721 | 54.30557 | 53.31309 | [Review](comparisons/unified-frame/training-controls.md) |
| Occluded material training 2k | 37.20606 | 54.40101 | 53.80125 | [Review](comparisons/unified-frame/training-controls.md) |
| Balanced gradients 2k | 37.20882 | 54.38300 | 53.76959 | [Review](comparisons/unified-frame/training-controls.md) |
| Packed proximal and color gate 7.5k | 33.06005 | 53.12607 | 52.54814 | [Review](comparisons/unified-frame/training-controls.md) |
| Paired lens observations 2k | 37.20671 | 54.36955 | 53.78433 | [Review](comparisons/unified-frame/paired-optics.md) |
| Color-risk camera model 2.5k | 37.12462 | 54.36964 | 53.61032 | [Review](comparisons/unified-frame/paired-optics.md) |
| Packed sensor 15k | 34.23787 | 53.64521 | 52.89861 | [Review](comparisons/unified-frame/paired-optics.md) |
| Calibrated camera projection 7k | 36.82350 | 54.18984 | 53.39179 | [Review](comparisons/unified-frame/read-likelihood.md) |
| Wide spectral input +500 | 36.78621 | 53.63805 | 52.66995 | [Review](comparisons/unified-frame/carrier-and-proximal.md) |
| Learned detector update 7.5k | 33.15146 | 53.20643 | 52.56519 | [Review](comparisons/unified-frame/carrier-and-proximal.md) |
| Camera projection +2.5k | 36.54945 | 54.19296 | 53.63694 | [Review](comparisons/unified-frame/carrier-and-proximal.md) |
| Native attention coupled +2.5k | 36.82059 | 54.09571 | 53.13973 | [Review](comparisons/unified-frame/native-attention.md) |
| Packed sensor 7.5k | 33.04238 | 53.37405 | 52.61033 | [Review](comparisons/unified-frame/native-sensor.md) |
| Native attention +2.5k | 36.82804 | 54.04645 | 53.13289 | [Review](comparisons/unified-frame/native-attention.md) |
| Camera source 28k | 37.27120 | 54.24751 | 53.43410 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Photographic material control | 37.25252 | 54.31894 | 53.94072 | [Review](comparisons/unified-frame/material-partition.md) |
| Woven surfaces 12k | 37.25297 | 54.29262 | 53.58676 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Signed material response | 37.25601 | 54.28693 | 53.96152 | [Review](comparisons/unified-frame/material-partition.md) |
| Decoder PSF coefficients | 37.26833 | 54.29086 | 53.64903 | [Review](comparisons/unified-frame/optical-response.md) |
| Directional decoder | 37.26775 | 54.34484 | 53.89709 | [Review](comparisons/unified-frame/photographic-response.md) |
| Packed spatial teacher 18k | 34.45138 | 54.06394 | 53.54279 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Full optical continuation | 37.20673 | 54.34028 | 53.91615 | [Review](comparisons/unified-frame/shared-decoder.md) |
| Mean radiance training 12k | 37.25247 | 54.29347 | 53.59061 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Circular pupil in decoder | 37.26797 | 54.29474 | 53.89253 | [Review](comparisons/unified-frame/shared-decoder.md) |
| Fitted decoder layers | 37.26797 | 54.29474 | 53.89253 | [Review](comparisons/unified-frame/shared-decoder.md) |
| Independent teacher 12k | 37.25259 | 54.28634 | 53.57722 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Crossed photo exposures 16k | 37.25391 | 54.28287 | 53.65733 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Photographic phase response | 37.21206 | 54.23081 | 54.08258 | [Review](comparisons/unified-frame/cfa-and-photographic-readouts.md) |
| Woven material 16k | 37.25804 | 54.25594 | 53.66095 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Physical camera 20k | 37.24578 | 54.30111 | 53.67337 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Photographic transfer | 37.24289 | 54.22855 | 53.86947 | [Review](comparisons/unified-frame/photographic-transfer.md) |
| Physical camera 24k | 37.24905 | 54.28922 | 53.73262 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Optical teacher 24k | 37.27001 | 54.25367 | 53.58954 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Noise covariance projection | 37.26727 | 54.26650 | 53.94997 | [Review](comparisons/unified-frame/photographic-transfer.md) |
| PSF initialization 32k | 37.27770 | 54.27586 | 53.72451 | [Review](comparisons/unified-frame/optical-teacher-controls.md) |
| Rank-four backbone transfer | 37.24674 | 54.19139 | 53.87347 | [Review](comparisons/unified-frame/single-decoder-comparison.md) |
| Crossed Bayer readouts 6k | 37.25248 | 54.24423 | 53.74295 | [Review](comparisons/unified-frame/single-decoder-comparison.md) |
| Narrow hidden channels | 35.63554 | 53.92965 | 53.68769 | [Review](comparisons/unified-frame/single-decoder-comparison.md) |
| Exposure-conditioned activations | 37.22433 | 54.29543 | 53.85861 | [Review](comparisons/unified-frame/local-green-conditioning.md) |
| Two green lattice activations | 37.19473 | 54.29988 | 53.88917 | [Review](comparisons/unified-frame/local-green-conditioning.md) |
| Warm NAF-X at 2k | 31.80012 | 50.86462 | 49.15956 | [Review](comparisons/unified-frame/native-nafx-2000.md) |
| Two-block NAF-X at 2k | 31.81942 | 51.02621 | 49.59260 | [Review](comparisons/unified-frame/native-bakeoff-triage.md) |
| Warm NAFNet at 2k | 34.44627 | 53.73406 | 53.70300 | [Review](comparisons/unified-frame/native-bakeoff-triage.md) |
| Asinh NAFNet at 2k | 34.31274 | 53.74287 | 53.68094 | [Review](comparisons/unified-frame/native-bakeoff-triage.md) |
| Warm NAF-X at 10k | 33.10562 | 53.02120 | 52.44540 | [Review](comparisons/unified-frame/native-bakeoff-triage.md) |
| Warm NAFNet at 80k | 36.74398 | 53.83179 | 53.84771 | [Review](results/native-nafnet-warm-080000/report.md) |
| NAFNet Stage 1B +240k | 37.54250 | 53.78504 | 53.83170 | [Review](results/native-nafnet-warm-corpus-v2-240000/report.md) |
| NAFNet Stage 2 +24k | 37.54250 | 53.78504 | 53.83170 | [Review](results/native-nafnet-corpus-v2-optics-024000/report.md) |
| NAFNet detail +72k | 37.54483 | 53.72529 | 53.63959 | [Review](results/native-nafnet-detail-072000/report.md) |
| NAFNet directional +24k | 37.54483 | 53.72529 | 53.63959 | [Review](results/native-nafnet-directional-024000/report.md) |
| NAFNet student +84k | 36.53510 | 53.57792 | 53.54836 | [Review](results/native-nafnet-detail-student-084000/report.md) |
| NAFNet Compact +12k | 37.40000 | 54.11876 | 53.80203 | [Review](results/native-nafnet-compact-012000/report.md) |
| NAFNet Bands +12k | 37.39901 | 54.11855 | 53.80278 | [Review](results/native-nafnet-bands-012000/report.md) |
| NAFNet Locality +12k | 37.39873 | 54.12800 | 53.81132 | [Review](results/native-nafnet-locality-012000/report.md) |
| NAFNet Envelope +12k | 37.39777 | 54.12554 | 53.80012 | [Review](results/native-nafnet-envelope-012000/report.md) |
| NAFNet Fade +12k | 37.36428 | 54.16296 | 53.82986 | [Review](results/native-nafnet-fade-012000/report.md) |
| NAFNet Balance +12k | 37.25562 | 54.07202 | 53.72146 | [Review](results/native-nafnet-balance-012000/report.md) |
| NAFNet FiLM +12k | 37.25351 | 54.09652 | 53.75867 | [Review](results/native-nafnet-film-012000/report.md) |
| NAFNet Multiscale +12k | 37.26111 | 54.00057 | 53.63395 | [Review](results/native-nafnet-multiscale-012000/report.md) |
| NAFNet Generalbase +12k | 37.32739 | 54.04764 | 53.73962 | [Review](results/native-nafnet-generalbase-012000/report.md) |
| NAFNet Innovation +12k | 37.32849 | 54.07891 | 53.75829 | [Review](results/native-nafnet-innovation-012000/report.md) |
| NAFNet General28 +12k | 37.36478 | 54.00393 | 53.75064 | [Review](results/native-nafnet-general28-012000/report.md) |
| NAFNet Gentle28 +12k | 37.37935 | 54.04528 | 53.82598 | [Review](results/native-nafnet-gentle28-012000/report.md) |
| NAFNet General4 +12k | 37.04390 | 54.03383 | 53.71226 | [Review](results/native-nafnet-general4-012000/report.md) |
| NAFNet General28 +6k | 37.37993 | 54.17965 | 53.90172 | [Review](results/native-nafnet-general28-006000/report.md) |
| NAFNet General28 +9k | 37.36856 | 54.10535 | 53.81622 | [Review](results/native-nafnet-general28-009000/report.md) |
| NAFNet Gentle28 +6k | 37.38610 | 54.16511 | 53.93396 | [Review](results/native-nafnet-gentle28-006000/report.md) |
| NAFNet Gentle28 +9k | 37.38120 | 54.08637 | 53.86342 | [Review](results/native-nafnet-gentle28-009000/report.md) |
| NAFNet Anchor28 +12k | 37.37715 | 54.03722 | 53.74577 | [Review](results/native-nafnet-anchor28-012000/report.md) |
| NAFNet Pairs28 +12k | 37.36320 | 54.03647 | 53.76419 | [Review](results/native-nafnet-pairs28-012000/report.md) |
| NAFNet Noise28 +12k | 37.36348 | 54.01510 | 53.77269 | [Review](results/native-nafnet-noise28-012000/report.md) |

[CSV](results/version-PSNR-history-corpus-v76.csv) · [Source records, checkpoint hashes and evaluation metadata](results/version-PSNR-history-corpus-v76.json) · [SVG](images/version-PSNR-history.svg) · [PDF](images/version-PSNR-history.pdf). Rebuild from the shipped JSON with `source scripts/env.sh` then `.venv/bin/python scripts/plot_version_history.py`; `--refresh-sources` additionally audits and recollects the original local report archives. `--data docs/results/NAME.json` chooses another recorded registry. These figures reuse completed reports and perform no model inference. Native noisy/restored/reference crops remain in each linked review and the README.

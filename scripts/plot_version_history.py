"""Build a source-bound descriptive PSNR history from completed primary reports."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import tarfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODEL_SELECTION = REPO / "configs/current-model.json"
CORPUS_REGISTRY_VERSION = 76
NATIVE_SENSOR_ENDPOINTS = {
    "native-nafx-warm-002000": ("Warm NAF-X at 2k", "comparisons/unified-frame/native-nafx-2000.md"),
    "native-nafx-two-002000": ("Two-block NAF-X at 2k", "comparisons/unified-frame/native-bakeoff-triage.md"),
    "native-nafnet-warm-002000": ("Warm NAFNet at 2k", "comparisons/unified-frame/native-bakeoff-triage.md"),
    "native-nafnet-asinh-002000": ("Asinh NAFNet at 2k", "comparisons/unified-frame/native-bakeoff-triage.md"),
    "native-nafx-warm-010000": ("Warm NAF-X at 10k", "comparisons/unified-frame/native-bakeoff-triage.md"),
    "native-nafnet-warm-corpus-v2-240000": ("NAFNet Stage 1B +240k", "results/native-nafnet-warm-corpus-v2-240000/report.md"),
    "native-nafnet-corpus-v2-optics-024000": ("NAFNet Stage 2 +24k", "results/native-nafnet-corpus-v2-optics-024000/report.md"),
    "native-nafnet-detail-072000": ("NAFNet detail +72k", "results/native-nafnet-detail-072000/report.md"),
    "native-nafnet-directional-024000": ("NAFNet directional +24k", "results/native-nafnet-directional-024000/report.md"),
    "native-nafnet-detail-student-084000": ("NAFNet student +84k", "results/native-nafnet-detail-student-084000/report.md"),
    "native-nafnet-compact-012000": ("NAFNet Compact +12k", "results/native-nafnet-compact-012000/report.md"),
    "native-nafnet-bands-012000": ("NAFNet Bands +12k", "results/native-nafnet-bands-012000/report.md"),
    "native-nafnet-locality-012000": ("NAFNet Locality +12k", "results/native-nafnet-locality-012000/report.md"),
    "native-nafnet-envelope-012000": ("NAFNet Envelope +12k", "results/native-nafnet-envelope-012000/report.md"),
    "native-nafnet-fade-012000": ("NAFNet Fade +12k", "results/native-nafnet-fade-012000/report.md"),
    "native-nafnet-balance-012000": ("NAFNet Balance +12k", "results/native-nafnet-balance-012000/report.md"),
    "native-nafnet-film-012000": ("NAFNet FiLM +12k", "results/native-nafnet-film-012000/report.md"),
    "native-nafnet-multiscale-012000": ("NAFNet Multiscale +12k", "results/native-nafnet-multiscale-012000/report.md"),
    "native-nafnet-generalbase-012000": ("NAFNet Generalbase +12k", "results/native-nafnet-generalbase-012000/report.md"),
    "native-nafnet-innovation-012000": ("NAFNet Innovation +12k", "results/native-nafnet-innovation-012000/report.md"),
    "native-nafnet-general28-012000": ("NAFNet General28 +12k", "results/native-nafnet-general28-012000/report.md"),
    "native-nafnet-gentle28-012000": ("NAFNet Gentle28 +12k", "results/native-nafnet-gentle28-012000/report.md"),
    "native-nafnet-general4-012000": ("NAFNet General4 +12k", "results/native-nafnet-general4-012000/report.md"),
    "native-nafnet-general28-006000": ("NAFNet General28 +6k", "results/native-nafnet-general28-006000/report.md"),
    "native-nafnet-general28-009000": ("NAFNet General28 +9k", "results/native-nafnet-general28-009000/report.md"),
    "native-nafnet-gentle28-006000": ("NAFNet Gentle28 +6k", "results/native-nafnet-gentle28-006000/report.md"),
    "native-nafnet-gentle28-009000": ("NAFNet Gentle28 +9k", "results/native-nafnet-gentle28-009000/report.md"),
    "native-nafnet-anchor28-012000": ("NAFNet Anchor28 +12k", "results/native-nafnet-anchor28-012000/report.md"),
    "native-nafnet-pairs28-012000": ("NAFNet Pairs28 +12k", "results/native-nafnet-pairs28-012000/report.md"),
    "native-nafnet-noise28-012000": ("NAFNet Noise28 +12k", "results/native-nafnet-noise28-012000/report.md"),
    "native-nafnet-warm-080000": ("Warm NAFNet at 80k", "results/native-nafnet-warm-080000/report.md"),
    "cfa-rank4-static": ("Rank-four backbone transfer", "comparisons/unified-frame/single-decoder-comparison.md"),
    "cfa-joint-6000": ("Crossed Bayer readouts 6k", "comparisons/unified-frame/single-decoder-comparison.md"),
    "channel-student-512": ("Narrow hidden channels", "comparisons/unified-frame/single-decoder-comparison.md"),
    "exposure-conditioned-384": ("Exposure-conditioned activations", "comparisons/unified-frame/local-green-conditioning.md"),
    "green-evidence-384": ("Two green lattice activations", "comparisons/unified-frame/local-green-conditioning.md"),
    "psf-initialized-32000": ("PSF initialization 32k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "texture-transfer-768": ("Photographic transfer", "comparisons/unified-frame/photographic-transfer.md"),
    "physical-camera-24000": ("Physical camera 24k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "frame-teacher-24000": ("Optical teacher 24k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "covariance-transfer-96": ("Noise covariance projection", "comparisons/unified-frame/photographic-transfer.md"),
    "photographic-phase-1152": ("Photographic phase response", "comparisons/unified-frame/cfa-and-photographic-readouts.md"),
    "woven-frame-16000": ("Woven material 16k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "physical-camera-20000": ("Physical camera 20k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "circular-pupil-576": ("Circular pupil in decoder", "comparisons/unified-frame/shared-decoder.md"),
    "stage-mixture-288": ("Fitted decoder layers", "comparisons/unified-frame/shared-decoder.md"),
    "independent-teacher-12000": ("Independent teacher 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "differential-photo-16000": ("Crossed photo exposures 16k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "orientation-decoder-16480": ("Directional decoder", "comparisons/unified-frame/photographic-response.md"),
    "naf-spatial-hint-18000": ("Packed spatial teacher 18k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "joint-spatial-optics-2500": ("Full optical continuation", "comparisons/unified-frame/shared-decoder.md"),
    "radiance-mean-12000": ("Mean radiance training 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "partition-signed-384": ("Signed material response", "comparisons/unified-frame/material-partition.md"),
    "decoder-psf-16800": ("Decoder PSF coefficients", "comparisons/unified-frame/optical-response.md"),
    "partition-control-384": ("Photographic material control", "comparisons/unified-frame/material-partition.md"),
    "woven-frame-12000": ("Woven surfaces 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "source-radiance-28000": ("Camera source 28k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "decoder-rate-12000": ("Higher decoder rate 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "differential-photo-12000": ("Crossed photo exposures 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "fusion-origin-16000": ("Calibrated weight average", "comparisons/unified-frame/optical-teacher-controls.md"),
    "measured-output-12000": ("Joint PSF output 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "frame-teacher-12000": ("V7 optical teacher 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "orientation-teacher-12000": ("Orientation teacher 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "camera-fusion-16000": ("Camera weight average", "comparisons/unified-frame/optical-teacher-controls.md"),
    "psf-initialized-12000": ("PSF initialization 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "continuous-long-16000": ("Continuous sensor 16k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "projected-teacher-12000": ("Projected teacher 12k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "measured-output-8000": ("Measured PSF output 8k", "comparisons/unified-frame/optical-teacher-controls.md"),
    "identifiable-psf-12000": ("Paired sharp targets 12k", "comparisons/unified-frame/sensor-training-controls.md"),
    "source-radiance-16000": ("Camera-source sampling 16k", "comparisons/unified-frame/sensor-training-controls.md"),
    "blind-presence-12000": ("Calibrated lens presence 12k", "comparisons/unified-frame/sensor-training-controls.md"),
    "continuous-long-12000": ("Continuous sensor 12k", "comparisons/unified-frame/sensor-training-controls.md"),
    "block-color-10000": ("Block color 10k", "comparisons/unified-frame/sensor-training-controls.md"),
    "blind-optics-12000": ("Blind optics 12k", "comparisons/unified-frame/sensor-training-controls.md"),
    "paired-read-4000": ("Independent readouts 4k", "comparisons/unified-frame/sensor-training-controls.md"),
    "packed-camera-anchor-7500": ("Packed camera anchor 7.5k", "comparisons/unified-frame/sensor-training-controls.md"),
    "psf-teaching-control-8000": ("Optical teacher 8k", "comparisons/unified-frame/sensor-training-controls.md"),
    "continuous-sensor-8000": ("Continuous sensor 8k", "comparisons/unified-frame/sensor-training-controls.md"),
    "continuous-long-10000": ("Continuous sensor 10k", "comparisons/unified-frame/sensor-training-controls.md"),
    "profile-psf-8800": ("Optical profiles 8.8k", "comparisons/unified-frame/sensor-training-controls.md"),
    "repeat-variance-4000": ("Repeat-exposure variance 4k", "comparisons/unified-frame/photo-variance-phase.md"),
    "phase-exposures-6000": ("Translated surfaces 6k", "comparisons/unified-frame/photo-variance-phase.md"),
    "psf-channel-8800": ("Fitted PSF columns 8.8k", "comparisons/unified-frame/photo-variance-phase.md"),
    "local-risk-floor-4000": ("Noise-normalized risk 4k", "comparisons/unified-frame/source-sampling.md"),
    "source-radiance-6000": ("Camera sampling 6k", "comparisons/unified-frame/source-sampling.md"),
    "photographic-surfaces-6000": ("Photographic surfaces 6k", "comparisons/unified-frame/source-sampling.md"),
    "source-radiance-8000": ("Camera sampling 8k", "comparisons/unified-frame/source-sampling.md"),
    "paired-lens-8000": ("Paired lens observations 8k", "comparisons/unified-frame/camera-trajectory.md"),
    "read-likelihood-2000": ("Read likelihood 2k", "comparisons/unified-frame/camera-trajectory.md"),
    "optical-encoder-4000": ("Optical encoder 4k", "comparisons/unified-frame/camera-trajectory.md"),
    "green-spectrum-8000": ("Green-reference attention 8k", "comparisons/unified-frame/training-controls.md"),
    "occluded-transfer-2000": ("Occluded material training 2k", "comparisons/unified-frame/training-controls.md"),
    "balanced-tasks-2000": ("Balanced gradients 2k", "comparisons/unified-frame/training-controls.md"),
    "packed-prox-7500": ("Packed proximal and color gate 7.5k", "comparisons/unified-frame/training-controls.md"),
    "paired-lens-2000": ("Paired lens observations 2k", "comparisons/unified-frame/paired-optics.md"),
    "color-risk-2500": ("Color-risk camera model 2.5k", "comparisons/unified-frame/paired-optics.md"),
    "packed-sensor-15000": ("Packed sensor 15k", "comparisons/unified-frame/paired-optics.md"),
    "calibrated-camera-7000": ("Calibrated camera projection 7k", "comparisons/unified-frame/read-likelihood.md"),
    "linear-spectrum-500": ("Wide spectral input +500", "comparisons/unified-frame/carrier-and-proximal.md"),
    "prox-only-7500": ("Learned detector update 7.5k", "comparisons/unified-frame/carrier-and-proximal.md"),
    "camera-stem-2500": ("Camera projection +2.5k", "comparisons/unified-frame/carrier-and-proximal.md"),
    "native-frame-coupled-host-2500": ("Native attention coupled +2.5k", "comparisons/unified-frame/native-attention.md"),
    "packed-parent-7500": ("Packed sensor 7.5k", "comparisons/unified-frame/native-sensor.md"),
    "native-frame-warm-2500": ("Native attention +2.5k", "comparisons/unified-frame/native-attention.md"),
}
NATIVE_CORPUS_STEPS = (1000, 5000, 18_000, 50_000, 100_000)
COVERAGE_NOTE = (
    "**Coverage reviewed January 1, 2027.** [Noise28](results/native-nafnet-noise28-012000/report.md) "
    "changes full427 by −0.001 dB and known/unseen cameras by +0.011/+0.022 dB versus General28 at 12k. "
    "[Pairs28](results/native-nafnet-pairs28-012000/report.md) "
    "changes full427 by −0.002 dB and known/unseen cameras by +0.033/+0.014 dB versus General28 at 12k. "
    "[Anchor28](results/native-nafnet-anchor28-012000/report.md) "
    "gains 0.012 dB on full427 and 0.009 dB on ordinary noise over General28 at 12k. "
    "The changes on the known and unseen camera panels are +0.033 and −0.005 dB. "
    "[General4](results/native-nafnet-general4-012000/report.md) "
    "trails Quality by 0.204 dB over 427 photos. [General28 and Gentle28 at 6k and 9k](results/nafnet-refinement/report.md#compare-saved-weights) "
    "are intermediate EMAs from their 12k schedules. Both score best at 6k on all seven conditions combined and on both camera panels. "
    "[Gentle28 at 12k](results/native-nafnet-gentle28-012000/report.md) "
    "gains 0.015 dB on full427, 0.007 on ordinary noise and 0.041 / 0.075 on known / unseen cameras over General28. "
    "Shadow and ISO 12800 scores move less than 0.001 dB. "
    "[General28](results/native-nafnet-general28-012000/report.md) "
    "gains 0.037 dB on full427 over Generalbase and 0.030 dB on ordinary noise. "
    "It loses 0.044 dB on known cameras and gains 0.011 dB on unseen cameras. "
    "[Generalbase](results/native-nafnet-generalbase-012000/report.md) "
    "and [Innovation](results/native-nafnet-innovation-012000/report.md) gain 0.066 and 0.067 dB on full427 "
    "over Multiscale. They still trail Quality by 0.087 and 0.085 dB on ordinary noise. "
    "[Multiscale](results/native-nafnet-multiscale-012000/report.md) "
    "gains 0.0076 dB on full427 against FiLM and loses 0.096 and 0.125 dB on known and unseen cameras. "
    "[Balance](results/native-nafnet-balance-012000/report.md) "
    "and [FiLM](results/native-nafnet-film-012000/report.md) trail Quality by 0.130 dB on ordinary photos. "
    "Both trail Fade on all three panels. [Fade](results/native-nafnet-fade-012000/report.md) "
    "at 12k loses 0.0335 dB on photos versus Envelope while gaining 0.037 and 0.030 dB on known and unseen cameras. "
    "[Compact](results/native-nafnet-compact-012000/report.md), "
    "[Bands](results/native-nafnet-bands-012000/report.md), [Locality](results/native-nafnet-locality-012000/report.md) "
    "and [Envelope](results/native-nafnet-envelope-012000/report.md) at 12k beat Quality by 0.150–0.153 dB "
    "across seven photo conditions. All four trail Quality on ordinary noise and the two camera panels. "
    "The [18-block student at 84k](results/native-nafnet-detail-student-084000/report.md) "
    "trails its Directional parent by 1.010 dB on photos, 0.147 dB on known cameras and 0.091 dB on unseen cameras. "
    "[Detail 72k](results/native-nafnet-detail-072000/report.md) and "
    "[Directional 24k](results/native-nafnet-directional-024000/report.md) match on all three panels with zero lens prior. "
    "Both gain 0.002 dB on photos and lose 0.060 and 0.192 dB on known and unseen cameras relative to the original Stage 2. "
    "The [Quality 2 policy](results/quality2-preview/report.md) has no full-panel entry. "
    "Both [Stage 1B](results/native-nafnet-warm-corpus-v2-240000/report.md) and "
    "[Stage 2](results/native-nafnet-corpus-v2-optics-024000/report.md) completed all three panels. Their zero-prior scores match because Stage 2 changes only the optical readout. "
    "The [completed 80k NAFNet](results/native-nafnet-warm-080000/report.md) "
    "has all three primary panels. The [native backbone comparison](comparisons/unified-frame/native-bakeoff-triage.md) "
    "includes full 427-photo, known-camera and unseen-camera results for warm NAFNet and its asinh control at 2k, both NAF-X depths at 2k, and the one-block warm NAF-X at 10k. "
    "Intermediate development-subset measurements are reported separately. "
    "The rank-four backbone transfer, narrow-channel decoder, crossed Bayer continuation, two internal exposure fits, completed 32k PSF continuation, independent complex texture fit, covariance-projected filters, 24k camera and optical-teacher continuations, photographic phase training, woven material at 16k, the fitted decoder layers, circular-pupil decoder, independent teacher 12k, 16k crossed photographic exposures, full optical continuation, fitted directional decoder, 12k mean-radiance and 18k packed spatial teacher, both matched material fits, the fitted optical decoder, 12k woven training, higher decoder learning rate, crossed photographic exposures and 28k camera-source continuation have full 427-photo and known/unseen camera scores. [Joint PSF output, orientation and V7 teachers, camera weight averaging and camera continuations](comparisons/unified-frame/optical-teacher-controls.md) have independently measured full-photo and camera panels. [Paired sharp targets, calibrated blind lens presence and 16k camera-source training](comparisons/unified-frame/sensor-training-controls.md) have completed the 427-photo and known/unseen-camera panels. [Independent readouts, block color, blind optics, the packed camera anchor and the 12k sensor continuation](comparisons/unified-frame/sensor-training-controls.md) have measured photo and known/unseen camera scores. [Continuous sensor noise and calibrated optical teaching](comparisons/unified-frame/sensor-training-controls.md) cover the two 8k controls, their 10k continuation and the explicit 8.8k edge-profile fit. [Repeat exposures, subpixel translations and fitted optical conditioning](comparisons/unified-frame/photo-variance-phase.md) include all three primary panels, 512-photo SNR and both native fence comparisons. [Noise-normalized risk, camera-source sampling and photographed materials](comparisons/unified-frame/source-sampling.md) include all three primary panels, independent SNR and both native fence comparisons. [Longer paired-optics training, read likelihood and optical conditioning](comparisons/unified-frame/camera-trajectory.md) have full photo, camera, six-repeat SNR and fixed native comparisons. The [green-reference, occluded-material, balanced-gradient and packed proximal endpoints](comparisons/unified-frame/training-controls.md) have the full photo and camera panels, six-repeat SNR and both native fence reviews. The [paired lens, color-risk and 15k packed sensor models](comparisons/unified-frame/paired-optics.md) have complete photo and known/unseen camera panels, independent SNR and fixed native reviews. The [7k calibrated camera projection](comparisons/unified-frame/read-likelihood.md) has full photo and camera panels. The [wide spectral input, learned detector update and camera-projection endpoints](comparisons/unified-frame/carrier-and-proximal.md) have full photo and measured-camera panels, independent SNR and native image comparisons. The [native attention warm start](comparisons/unified-frame/native-attention.md) and its matched camera-noise trajectory both have full photo and measured-camera panels. The [7,500-update packed sensor control](comparisons/unified-frame/native-sensor.md) has full photo and measured-camera panels from training its restoration trunk from scratch. Both 64,000-update sensor-frame networks have photo and camera panels, independent SNR and native controls. The [window-attention model](comparisons/unified-frame/README.md) and [green cross-spectrum model](comparisons/unified-frame/spectrum.md) share training through update 33,000. The [finite-material training comparison](comparisons/unified-frame/factorial.md) includes the fixed photo and camera panels for the trained endpoint and both matched trajectory controls. Six preceding [DRUNet-scale signed-GAT endpoints](comparisons/unified-physics/README.md) have fixed photo and measured camera panels with internally estimated CA and blur. The separate [paired lens fit](results/unified-lens-pairs-v1/README.md) has optical and native evaluations only. Both [single-view optical inverse endpoints](comparisons/ca-optical-inverse/README.md) have all three primary panels. They compare a trained optical readout and a jointly tuned photographic decoder. Four trained [texture-support models](comparisons/spectral-support/README.md) and their [boundary-aware composition](comparisons/spectral-boundary/README.md) include fixed photo and camera scores, repeat-exposure SNR and texture-boundary controls. The four earlier trained [Spectral CA endpoints and their measured-color inference comparison](comparisons/spectral-ca/README.md) have all three standard panels and separate calibrated optics and wire measurements. The [standalone Direct CA model](comparisons/direct-ca/README.md) "
    "has all three standard panels at zero supplied CA, alongside separate calibrated optical tests. Corpus 20k and Corpus 100k have "
    "completed the fixed photo and both camera panels. The [packed-Bayer research models](packed-unfolded-review.md) also have all three panels. "
    "The [native nine-block Corpus checkpoints](native-corpus-100k.md) have fixed photo and camera measurements at 1,000, 5,000, 18,000, 50,000 and 100,000 updates. "
    "Corpus 100k gains 0.20739 dB on the 427-photo panel over V120, with "
    "a 0.03046 dB unseen-camera loss. "
    "[Corpus 20k](full-corpus-control20k-primary.md) · "
    "[Corpus 100k](full-corpus-long100k.md#broader-evaluation). "
    "Both matched scene 12k endpoints have [completed fixed camera panels](expanded-scene-12000-cameras.md). "
    "The matched near-ADC 800-update endpoints also have [completed camera panels](near-adc-bridge-cameras.md). "
    "The matched scene 50k pair and two 512-update continuations have "
    "[completed fixed photo and camera panels](scene-50000-cameras.md). "
    "The two independent-redraw endpoints also have "
    "[completed fixed camera panels](local-redraw-average.md#fixed-camera-panels). "
    "The mean-redraw parent and three repeat and gap continuations have completed "
    "[the fixed photo panel](local-redraw-stability.md#fixed-photo-panel) and "
    "[both camera panels](local-redraw-stability.md#fixed-camera-panels). "
    "The three signed wire continuations have completed "
    "[the fixed photo panel](local-wire-response.md#fixed-photo-panel) and "
    "[both camera panels](local-wire-response.md#fixed-camera-panels). "
    "The continuing-wire trial has "
    "[completed fixed camera panels](local-continuing-wire.md#fixed-camera-panels). "
    "Both regional weak-wire endpoints have completed "
    "[the fixed photo panel](local-regional-wire-1024.md#fixed-photo-panel) and "
    "[both camera panels](local-regional-wire-1024.md#fixed-camera-panels). "
    "The mixed-optics arm has completed "
    "[the fixed photo panel](local-optical-mixture-1024.md#fixed-photo-panel) and "
    "[both camera panels](local-optical-mixture-1024.md#fixed-camera-panels). "
    "The V131 point uses the independent CPU-to-CPU audit: photo 37.08008 dB, "
    "known/unseen CFA 54.31993/53.96491 dB. Its photo gain has unseen-camera and "
    "ADC-color costs; see the [broad review](v131-broad-primary.md). "
    "V132 has only a targeted endpoint review, and V198/V200 and later detail "
    "components use different panels. They do not have comparable full427 points "
    "here. The opt-in V131 ADC-only repair is not a second all-condition point. "
    "The [previous chart and registry](history/before-2026-11-17-cleanup/performance-history.md) "
    "are preserved."
)
STUDIES = [
    ("geometry-corpus-v34-v36-review.json", [32, 34, 35, 36], "geometry-corpus-v34-v36-review.md"),
    ("native-corpus-2k-review.json", [37, 39, 43], "native-corpus-2k-review.md"),
    (
        "long-commons-v63-v64-original20k-review.json",
        [63, 64],
        "long-commons-v63-v64-original20k-review.md",
    ),
    (
        "normalization-v68-v69-original4k-review.json",
        [68, 69],
        "normalization-v68-v69-original4k-review.md",
    ),
    (
        "packed-isotropic-mixed16-quarter-review-v1.json",
        [72, 73],
        "packed-isotropic-mixed16-quarter-review.md",
    ),
    (
        "reconstruction-objective-first1k-complete-v1.json",
        [74, 75],
        "reconstruction-objective-first1k-review.md",
    ),
    (
        "camera-supervision-first1k-complete-v1.json",
        [76, 77],
        "camera-supervision-first1k-review.md",
    ),
    (
        "directional-interval-original4k-complete-v1.json",
        [78, 79],
        "directional-interval-original4k-review.md",
    ),
    (
        "directional-bank-original4k-complete-v1.json",
        [80, 81],
        "directional-bank-original4k-review.md",
    ),
    (
        "bank-detachment-original4k-complete-v1.json",
        [82, 83],
        "bank-detachment-original4k-review.md",
    ),
    ("native-data-original20k-complete-v1.json", [84, 85], "native-data-original20k-review.md"),
    (
        "training-context-original4k-complete-v1.json",
        [86, 87],
        "training-context-original4k-review.md",
    ),
    ("spectral-original4k-primary-statistics-v1.json", [88, 89], "spectral-original4k-review.md"),
    ("late-rgb-original4k-primary-statistics-v1.json", [90, 91], "late-rgb-original4k-review.md"),
    (
        "late-rgb-head-only-original4k-primary-statistics-v1.json",
        [92],
        "late-rgb-head-only-original4k-review.md",
    ),
    (
        "v43-curated-original20k-primary-statistics-v1.json",
        [93, 94, 95],
        "v43-curated-original20k-review.md",
    ),
    (
        "v95-palette-primary-statistics-v1.json",
        [96, 97],
        "v95-flat-palette-quality-review.md",
    ),
    (
        "v95-adc-primary-statistics-v1.json",
        [98, 99],
        "v95-adc-training-quality-review.md",
    ),
    (
        "v84-curated-quality-primary-statistics-v1.json",
        [100, 101],
        "v84-curated-quality-review.md",
    ),
    (
        "v101-detail-diversity-primary-statistics-v1.json",
        [102, 103],
        "v102-v103-quality-review.md",
    ),
    (
        "v104-reviewed-corpus-primary-statistics-v1.json",
        [104],
        "v104-reviewed-corpus-quality.md",
    ),
    ("v111-v112-primary-quality-v1.json", [111, 112], "v111-v112-primary-quality.md"),
    ("v114-v115-quality-complete-v1.json", [114, 115], "v114-v115-quality.md"),
    ("v116-quality-complete-v1.json", [116], "v116-quality.md"),
    ("v117-v118-quality-complete-v1.json", [117, 118], "v117-v118-quality.md"),
    ("v119-quality-complete-v1.json", [119], "v119-quality.md"),
    ("v120-v121-primary-v1.json", [120, 121], "v120-v121-primary.md"),
    ("v122-v123-quality-complete-v1.json", [122, 123], "v122-v123-quality.md"),
    (
        "v131-broad-completed-v1/audit-audited-comparisons-v2.json.gz",
        [131],
        "v131-broad-primary.md",
    ),
]
METRICS = {
    ("full427", "photo", "srgb_psnr"): "photo_srgb_PSNR",
    ("known", "real", "sensor_psnr"): "known_CFA_PSNR",
    ("unseen", "real", "sensor_psnr"): "unseen_CFA_PSNR",
}
# Each missing metric must be intentional; older studies still require all panels.
REQUIRED_METRICS_BY_STUDY = {
    "v104-reviewed-corpus-photo-statistics-v1.json": ("photo_srgb_PSNR",),
    "v111-camera-complete-v1.json": ("known_CFA_PSNR", "unseen_CFA_PSNR"),
}


def metric_points(points, field):
    """Omit unfinished panels rather than inventing or carrying forward a score."""
    completed = [p for p in points if field in p]
    for point in completed:
        value = point[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Completed {field} must be finite: {endpoint_label(point)}")
    return [p.get("plot_position", p["version"]) for p in completed], [p[field] for p in completed]


def endpoint_label(point):
    return point.get("label", f"V{point['version']}")


def working_reference(points, selection, version_override=None):
    name = selection.get("preferred_endpoint")
    version = selection.get("explicit_recommendation_override") or selection.get(
        "preferred_version"
    )
    if version_override is not None:
        name, version = None, version_override
    key, value = ("endpoint", name) if name else ("version", version)
    point = next((p for p in points if p.get(key) == value), None)
    if point is None:
        raise ValueError(f"Chart reference {key} {value} is absent from this registry")
    expected = selection.get("checkpoint", {}).get("sha256")
    if version_override is None and expected and point["checkpoint_sha256"] != expected:
        raise ValueError("Selected checkpoint differs from its evaluated endpoint")
    return point


def metric_text(point, field):
    return f"{point[field]:.5f}" if field in point else "pending"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_reference(item):
    path = Path(item["path"])
    assert digest(path) == item["sha256"], path
    return json.loads(path.read_text())


def primary(data):
    if "comparisons" in data:
        return data
    if "primary_comparisons" in data:
        return {"comparisons": data["primary_comparisons"]}
    value = data["primary_statistics"]
    if "data" in value:
        return value["data"]
    if "comparisons" in value:
        return value
    return checked_reference(value)


def collect():
    output, evidence = [], []
    for filename, versions, report in STUDIES:
        path = REPO / "docs/results" / filename
        source = json.loads(
            gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        )
        evidence.append(
            {
                "path": str(path.relative_to(REPO)),
                "sha256": digest(path),
                "versions": versions,
                "report": report,
            }
        )
        selected = {}
        if filename == "v131-broad-completed-v1/audit-audited-comparisons-v2.json.gz":
            # Use the canonical CPU-to-CPU independent audit, not the earlier
            # mixed-precision comparison or the four-material endpoint means.
            plan_path = path.with_name("producer-plan.json.gz")
            plan = json.loads(gzip.decompress(plan_path.read_bytes()))
            checkpoint = next(c for c in plan["checkpoints"] if c["arm"] == "V131")
            step = checkpoint["expected_lineage"]["step"]
            assert step == 20000
            point = {
                "version": 131,
                "checkpoint_sha256": checkpoint["sha256"],
                "endpoint": "step-20000",
                "step": step,
                "report": report,
                "source": filename,
                "evaluation_metadata": {},
            }
            evidence.append(
                {
                    "path": str(plan_path.relative_to(REPO)),
                    "sha256": digest(plan_path),
                    "versions": versions,
                    "report": report,
                }
            )
            for stage, field, metric, units, observations in (
                ("photo", "photo_srgb_PSNR", "srgb_psnr", 427, 11956),
                ("known", "known_CFA_PSNR", "sensor_psnr", 4, 72),
                ("unseen", "unseen_CFA_PSNR", "sensor_psnr", 5, 90),
            ):
                row = next(
                    r for r in source["stages"][stage]["comparisons"] if r["metric"] == metric
                )
                assert (row["units"], row["observations"]) == (units, observations)
                point[field] = row["current_mean"]
                point["evaluation_metadata"][stage] = {
                    "units": units,
                    "observations": observations,
                    "precision": "Independent NumPy64 audit of saved FP32 predictions",
                    "input_provenance": plan["stages"][stage],
                }
            selected[131] = point
        elif "runs" in source:
            for panel in ("full427", "known", "unseen"):
                if panel not in source["runs"]:
                    continue
                summary = source["runs"][panel]
                if "path" in summary and "sha256" in summary:
                    summary = checked_reference(summary)
                models = {m["label"]: m for m in summary["models"]}
                for row in summary["overall"]:
                    name = row["model"]
                    match = re.search(r"(?:-|\b)v(\d+)(?=:|-|\b)", name, re.IGNORECASE)
                    if not match or int(match[1]) not in versions:
                        continue
                    version = int(match[1])
                    model = models[name]
                    point = selected.setdefault(
                        version,
                        {
                            "version": version,
                            "checkpoint_sha256": model["sha256"],
                            "endpoint": f"step-{model['step']}",
                            "step": model["step"],
                            "report": report,
                            "source": filename,
                        },
                    )
                    assert point["checkpoint_sha256"] == model["sha256"]
                    effective = model.get("effective_model_config", model.get("model_config", {}))
                    if effective.get("adc_cfa_projection", False):
                        point["inference_policy"] = "ADC-only CFA projection"
                        point["endpoint"] = f"step-{model['step']} (ADC-projected)"
                    metric = "srgb_psnr" if panel == "full427" else "sensor_psnr"
                    if panel == "full427" and row["kind"] != "photo":
                        continue
                    field = "photo_srgb_PSNR" if panel == "full427" else panel + "_CFA_PSNR"
                    point[field] = row["metrics"][metric]["mean"]
                    point.setdefault("evaluation_metadata", {})[panel] = {
                        k: summary.get(k)
                        for k in (
                            "sources",
                            "protocol",
                            "precision",
                            "observation_and_metrics_precision",
                            "prepared_sha256",
                            "manifest_sha256",
                            "patch_size",
                            "native_crop",
                        )
                        if k in summary
                    }
        else:
            stats = primary(source)
            comparisons = stats["comparisons"]
            for row in comparisons:
                key = row.get("panel"), row.get("kind"), row.get("metric")
                if key not in METRICS:
                    continue
                assert row["sources"] == {"full427": 427, "known": 4, "unseen": 5}[row["panel"]]
                for side in ("first", "second"):
                    match = re.search(r"\bV(\d+)(?=\b|-|_)", row[side], re.IGNORECASE)
                    if not match or int(match[1]) not in versions:
                        continue
                    version, sha = int(match[1]), row[side + "_checkpoint_sha256"]
                    # Completed primary comparisons lead with their reviewed
                    # endpoint. Later own-parent/progress rows cannot replace it.
                    point = selected.setdefault(
                        version,
                        {
                            "version": version,
                            "checkpoint_sha256": sha,
                            "endpoint": row[side],
                            "report": report,
                            "source": filename,
                        },
                    )
                    if point["checkpoint_sha256"] != sha:
                        continue
                    value = row[side + "_source_balanced_mean"]
                    field = METRICS[key]
                    if field in point:
                        assert abs(point[field] - value) < 1e-9
                    point[field] = value
            # Bind raw evaluation provenance without re-evaluating predictions.
            for item in stats.get("sources", []):
                if not isinstance(item, dict):
                    continue
                for side in ("first", "second"):
                    entry = item.get(side, {})
                    if not isinstance(entry, dict):
                        continue
                    for point in selected.values():
                        if entry.get("checkpoint_sha256") == point["checkpoint_sha256"]:
                            point.setdefault("evaluation_sources", []).append(entry)
        assert set(selected) == set(versions), (filename, set(selected), versions)
        for point in selected.values():
            required = REQUIRED_METRICS_BY_STUDY.get(filename, tuple(METRICS.values()))
            assert all(k in point for k in required), (filename, point)
            for field in METRICS.values():
                metric_points([point], field)
            output.append(point)
    output.sort(key=lambda r: r["version"])
    assert len({r["version"] for r in output}) == len(output)
    return output, evidence


def attach_corpus_photo(point, path, arm, camera_models):
    """Attach a source-balanced fixed photo score with its verified collector."""
    photo = json.loads(path.read_text())
    archive = REPO / photo["archive"]["path"]
    assert photo["all_complete"] and digest(archive) == photo["archive"]["sha256"]
    with tarfile.open(archive) as bundle:
        result_bytes = bundle.extractfile("collector-result.json").read()
    assert hashlib.sha256(result_bytes).hexdigest() == photo["source_result"]["sha256"]
    primary = json.loads(result_bytes)
    assert primary["all_complete"] and primary["kind"] == "full" and primary["cases"] == 3162
    assert photo["photo_sources"] == len(photo["source_averages"]) == 427
    assert (photo["noise_conditions"], photo["CFAs"], photo["observations_per_model"]) == (7, 4, 11956)
    assert primary["models"] == photo["models"]
    for label in (arm, "V120"):
        assert photo["models"][label]["checkpoint"] == camera_models[label]["checkpoint"]
        row = next(
            row for row in primary["summaries"]["photo"]["overall"]
            if row["model"] == label and row["kind"] == "photo"
        )
        metric = row["metrics"]["srgb_psnr"]
        assert metric["count"] == 427
        assert math.isclose(
            metric["mean"], photo["source_balanced"][label]["srgb_psnr"], rel_tol=0, abs_tol=1e-11
        )
        if label == arm:
            point["photo_srgb_PSNR"] = metric["mean"]
    point["inference_policy"] = "EMA, CPU IEEE FP32, exact canonical inputs"
    point["evaluation_metadata"]["photo"] = {
        "photo_sources": 427,
        "observations_per_model": photo["observations_per_model"],
        "conditions": 7,
        "CFAs": 4,
        "canonical_inputs_sha256": photo["canonical_inputs"]["sha256"],
        "precision": "CPU IEEE FP32",
    }
    return photo, archive


def collect_corpus_endpoints():
    """Bind completed photo and camera panels for the named corpus endpoints."""
    directory = REPO / "docs/results"
    short_camera = directory / "full-corpus-control20k-camera-v1/summary.json"
    short_photo = directory / "full-corpus-control20k-primary-v1/primary.json"
    long_photo = directory / "full-corpus-long100k-primary-v1/primary.json"
    long_camera = directory / "full-corpus-long100k-camera-v1/publication.json"
    long_training = directory / "full-corpus-long100k-training-v1/publication.json"
    short, long, training = (
        json.loads(path.read_text()) for path in (short_camera, long_camera, long_training)
    )
    assert long["complete_camera_panels"]
    short_arm, long_arm = "scale-control20k", "scale-long100k"
    short_model, long_model = short["models"][short_arm], training["model"]
    assert all(model["weights"] == "EMA" for model in (short_model, long_model))
    long_archive = long_camera.with_name(Path(long["archive"]["path"]).name)
    assert digest(long_archive) == long["archive"]["sha256"]
    with tarfile.open(long_archive) as archive:
        long_panels = {
            stage: json.load(archive.extractfile(f"{stage}/analysis.json"))
            for stage in ("known", "unseen")
        }
    short_point = {
        "version": None,
        "label": "Corpus 20k",
        "endpoint": short_arm,
        "step": short_model["step"],
        "checkpoint_sha256": short_model["checkpoint"]["sha256"],
        "report": "full-corpus-control20k-primary.md",
        "source": str(short_photo.relative_to(directory)),
        "evaluation_metadata": {},
    }
    long_point = {
        "version": None,
        "label": "Corpus 100k",
        "endpoint": long_arm,
        "step": long_model["step"],
        "checkpoint_sha256": long_model["checkpoint"]["sha256"],
        "report": "full-corpus-long100k.md",
        "source": str(long_photo.relative_to(directory)),
        "evaluation_metadata": {},
    }
    short_panels = []
    for stage, batches, scenes in (("known", 24, 4), ("unseen", 30, 5)):
        short_path = short_camera.with_name(f"{stage}.json")
        short_panels.append(short_path)
        paired_panels = (
            (json.loads(short_path.read_text()), short_arm, short_model),
            (long_panels[stage], long_arm, long_model),
        )
        camera = long["results"][stage]
        assert (camera["batches"], camera["metric_rows"]) == (batches, scenes * 36)
        assert len(camera["scenes"]) == scenes * 2
        assert camera["overall"]["V120"]["sensor_psnr"] == short["measured_CFA_PSNR"][stage]["V120"]
        field = f"{stage}_CFA_PSNR"
        short_point[field] = short["measured_CFA_PSNR"][stage][short_arm]
        long_point[field] = camera["overall"][long_arm]["sensor_psnr"]
        for point, (panel, arm, model) in zip(
            (short_point, long_point), paired_panels, strict=True
        ):
            assert panel["models"][arm]["checkpoint"]["sha256"] == model["checkpoint"]["sha256"]
            assert panel["models"]["V120"]["checkpoint"] == short["models"]["V120"]["checkpoint"]
            assert len(panel["cases"]) == batches and len(panel["per_scene"]) == 2 * scenes
            assert all(check["scores_bit_exact"] for check in panel["metric_checks"])
            actual = next(row for row in panel["summary"]["overall"] if row["model"] == arm)
            assert actual["metrics"]["sensor_psnr"]["mean"] == point[field]
            point["evaluation_metadata"][stage] = {
                "scene_count": scenes,
                "native_crops_per_model": scenes * 18,
                "precision": "CPU IEEE FP32 with measured-CFA reference",
            }
    short_result, short_archive = attach_corpus_photo(short_point, short_photo, short_arm, short["models"])
    long_result, long_photo_archive = attach_corpus_photo(
        long_point, long_photo, long_arm, long_panels["known"]["models"]
    )
    assert short_result["canonical_inputs"] == long_result["canonical_inputs"]
    assert short_result["known_unseen_camera_PSNR"] == short["measured_CFA_PSNR"]
    for stage in ("known", "unseen"):
        assert long_result["known_unseen_camera_PSNR"][stage] == {
            arm: long["results"][stage]["overall"][arm]["sensor_psnr"] for arm in ("V120", long_arm)
        }
    evidence = [
        {
            "path": str(path.relative_to(REPO)),
            "sha256": digest(path),
            "endpoints": [point["endpoint"]],
            "report": point["report"],
        }
        for point, path in (
            (short_point, short_photo),
            (short_point, short_archive),
            (short_point, short_camera),
            *((short_point, path) for path in short_panels),
            (long_point, long_camera),
            (long_point, long_archive),
            (long_point, long_training),
            (long_point, long_photo),
            (long_point, long_photo_archive),
        )
    ]
    return [short_point, long_point], evidence


def collect_matched_camera_endpoints(path, report, prefix, labels, step):
    """Bind selected EMA checkpoints from a completed camera-only archive."""
    record = json.loads(path.read_text())
    assert record["complete_camera_panels"] and record["weights"] == "EMA"
    source = REPO / record["archive"]["path"]
    assert digest(source) == record["archive"]["sha256"]
    points = []
    for arm, label in labels.items():
        model = record["models"][arm]
        assert model["step"] == step
        points.append(
            {
                "version": None,
                "label": label,
                "endpoint": f"{prefix}-{arm}",
                "step": model["step"],
                "checkpoint_sha256": model["checkpoint"]["sha256"],
                "inference_policy": "EMA, CPU IEEE FP32, exact canonical inputs",
                "report": report,
                "source": str(path.relative_to(REPO / "docs/results")),
                "evaluation_metadata": {},
            }
        )
    with tarfile.open(source) as bundle:
        for stage, batches, scenes in (("known", 24, 4), ("unseen", 30, 5)):
            panel = record["panels"][stage]
            assert (panel["batches"], panel["scenes"], panel["crops_per_model"]) == (
                batches, scenes, scenes * 18
            )
            raw = bundle.extractfile(f"{stage}/analysis.json").read()
            assert hashlib.sha256(raw).hexdigest() == panel["analysis"]["sha256"]
            analyzed = json.loads(raw)
            assert analyzed["models"] == record["models"] and analyzed["stage"] == stage
            assert len(analyzed["cases"]) == batches
            for point, arm in zip(points, labels, strict=True):
                metric = next(r for r in analyzed["summary"]["overall"] if r["model"] == arm)
                mean = metric["metrics"]["sensor_psnr"]["mean"]
                assert metric["metrics"]["sensor_psnr"]["count"] == scenes
                assert mean == panel["overall"][arm]["sensor_psnr"]
                checks = [check for check in analyzed["metric_checks"] if check["arm"] == arm]
                assert len(checks) == batches and all(c["scores_bit_exact"] for c in checks)
                assert sum(c["native_predictions"] for c in checks) == scenes * 18
                point[f"{stage}_CFA_PSNR"] = mean
                point["evaluation_metadata"][stage] = {
                    "scene_count": scenes,
                    "native_crops_per_model": scenes * 18,
                    "canonical_inputs_sha256": record["canonical_inputs"]["sha256"],
                    "precision": "CPU IEEE FP32 with measured-CFA reference",
                }
    evidence = [
        {
            "path": str(p.relative_to(REPO)),
            "sha256": digest(p),
            "endpoints": [point["endpoint"] for point in points],
            "report": report,
        }
        for p in (path, source)
    ]
    return points, evidence


def collect_expanded_scene_endpoints():
    path = REPO / "docs/results/expanded-scene-12000-v2/matched-primary-cameras.json"
    models = json.loads(path.read_text())["models"]
    assert all(models[arm]["kind"] == "scene" for arm in ("none", "spatial"))
    return collect_matched_camera_endpoints(
        path, "expanded-scene-12000-cameras.md", "expanded-scene-12000",
        {"none": "Local-only 12k", "spatial": "Spatial 12k"}, 12000,
    )


def collect_near_adc_endpoints():
    directory = REPO / "docs/results"
    path = directory / "near-adc-camera-audit-v1/publication.json"
    training = directory / "near-adc-bridge-training-v1/completed-training.json"
    trained = json.loads(training.read_text())["models"]
    measured = json.loads(path.read_text())
    labels = {"bridge-control": "Noise control 800", "bridge-trained": "Near-ADC 800"}
    for arm, key in (("bridge-control", "control"), ("bridge-trained", "bridge")):
        expected, actual = trained[key], measured["models"][arm]
        assert expected["checkpoint"] == actual["checkpoint"]
        assert expected["weights_for_review"] == actual["weights"] == "EMA"
        assert expected["step"] == actual["step"] == 800
    report = "near-adc-bridge-cameras.md"
    points, evidence = collect_matched_camera_endpoints(path, report, "near-adc", labels, 800)
    evidence.append(
        {
            "path": str(training.relative_to(REPO)),
            "sha256": digest(training),
            "endpoints": [point["endpoint"] for point in points],
            "report": report,
        }
    )
    return points, evidence


def collect_compact_camera_endpoints(path, report, prefix, names):
    """Bind trained endpoints to a complete compact CUDA camera archive."""
    record = json.loads(path.read_text())
    assert record["complete_camera_panels"] and record["weights"] == "EMA"
    assert max(map(abs, record["V120_minus_archived_dB"].values())) < 1e-4
    archive = REPO / record["archive"]["path"]
    assert digest(archive) == record["archive"]["sha256"]
    points = []
    with tarfile.open(archive) as evidence:
        plan_data = evidence.extractfile("plan.json").read()
        assert hashlib.sha256(plan_data).hexdigest() == record["plan"]["sha256"]
        assert json.loads(plan_data)["models"] == record["models"]
        stage_results = {}
        for stage, count, scenes in (("known", 24, 4), ("unseen", 30, 5)):
            data = evidence.extractfile(f"{stage}/analysis.json").read()
            assert hashlib.sha256(data).hexdigest() == record["analysis"][stage]["sha256"]
            panel = json.loads(data)
            assert panel == record["panels"][stage] and panel["matching_canonical_arrays"]
            assert (panel["batches"], panel["scenes"], panel["crops_per_model"]) == (
                count, scenes, 18 * scenes,
            )
            assert len(panel["cases"]) == count
            for sequence, case in enumerate(panel["cases"]):
                raw = evidence.extractfile(f"{stage}/cases/{sequence:05d}.json").read()
                assert hashlib.sha256(raw).hexdigest() == case["sha256"]
                value = json.loads(raw)
                assert value["stage"] == stage and value["batch"] == sequence
                assert value["plan"] == record["plan"]
            stage_results[stage] = panel
        for arm, (label, step) in names.items():
            specification = record["models"][arm]
            assert specification["step"] == step and specification["kind"] == "scene"
            point = {
                "version": None,
                "label": label,
                "endpoint": f"{prefix}-{arm}",
                "step": step,
                "checkpoint_sha256": specification["checkpoint"]["sha256"],
                "inference_policy": "EMA, CUDA IEEE FP32, exact canonical inputs",
                "source": str(path.relative_to(REPO / "docs/results")),
                "report": report,
                "evaluation_metadata": {},
            }
            for stage, panel in stage_results.items():
                measurement = panel["overall"][arm]
                values = list(measurement["per_scene"].values())
                assert len(values) == panel["scenes"]
                assert math.isclose(sum(values) / len(values), measurement["sensor_psnr"])
                point[f"{stage}_CFA_PSNR"] = measurement["sensor_psnr"]
                point["evaluation_metadata"][stage] = {
                    "scene_count": panel["scenes"],
                    "native_crops_per_model": panel["crops_per_model"],
                    "canonical_inputs_sha256": record["canonical_inputs"]["sha256"],
                    "precision": record["precision"],
                }
            points.append(point)
    sources = [
        {
            "path": str(p.relative_to(REPO)),
            "sha256": digest(p),
            "endpoints": [point["endpoint"] for point in points],
            "report": report,
        }
        for p in (path, archive)
    ]
    return points, sources


def collect_compact_scene_endpoints():
    path = REPO / "docs/results/scene-050000-camera-v1/publication.json"
    names = {
        "none": ("Local 50k", 50000),
        "spatial": ("Spatial 50k", 50000),
        "absolute": ("Absolute +512", 512),
        "paired": ("Paired +512", 512),
    }
    report = "scene-50000-cameras.md"
    points, evidence = collect_compact_camera_endpoints(path, report, "scene-050000", names)
    photo = REPO / "docs/results/scene-050000-primary-v1/publication.json"
    evidence.extend(attach_compact_photo_endpoints(points, photo, path, names, report))
    return points, evidence


def attach_compact_photo_endpoints(points, source, camera_source, names, report):
    """Attach a compact CUDA photo panel after auditing all source observations."""
    photo = json.loads(source.read_text())
    camera = json.loads(camera_source.read_text())
    assert photo["complete"] and photo["weights"] == camera["weights"] == "EMA"
    matches = ("plan", "canonical_inputs", "models")
    assert all(photo[k] == camera[k] for k in matches)
    archive = REPO / photo["archive"]["path"]
    assert digest(archive) == photo["archive"]["sha256"]
    means = {}
    with tarfile.open(archive) as bundle:
        def load(name, ref):
            raw = bundle.extractfile(name).read()
            assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
            return json.loads(raw)

        result = load("collector-result.json", photo["collector"])
        plan = load("plan.json", photo["plan"])
        canonical = load("canonical-inputs.json", photo["canonical_inputs"])
        preflight = load("preflight.json", photo["qualification"])
        assert result["complete"] and result["scope"] == "full"
        assert result["counts"] == photo["counts"] == {"known": 24, "unseen": 30, "photo": 3108}
        assert all(result[k] == photo[k] for k in (*matches, "policy"))
        assert result["models"] == plan["models"] == preflight["models"]
        assert result["policy"] == plan["policy"] and result["policy"].startswith("CUDA")
        assert plan["canonical_inputs"] == result["canonical_inputs"]
        assert result["qualification"] == photo["qualification"]
        assert preflight["scope"] == "preflight" and preflight["plan"] == result["plan"]
        checks = preflight["V120_CPU_comparisons"]
        assert any(r["stage"] == "photo" for r in checks)
        assert max(abs(delta) for item in checks for delta in item["delta_dB"]) < 1e-4
        assert canonical["all_input_witnesses_exact"]
        witnesses = {r["batch"]: r for r in canonical["records"] if r["stage"] == "photo"}
        case_refs = {Path(r["path"]).stem: r for r in result["cases"]}
        assert len(case_refs) == len(result["cases"]) == 3162
        assert len(witnesses) == 3108
        samples = {arm: defaultdict(dict) for arm in result["models"]}
        axes = set()
        for index in range(3108):
            native = witnesses[index]
            case = load(f"photo/{index:05d}.json", case_refs[f"photo-{index:05d}"])
            assert case["plan"] == result["plan"] and case["arrays"] == native["arrays"]
            assert (case["stage"], case["batch"]) == ("photo", index)
            assert set(case["variants"]) == set(samples)
            context = native["context"]
            axis = (context["condition"]["name"], context["pattern"])
            axes.add(axis)
            for arm, variant in case["variants"].items():
                for row, source_id in zip(variant["rows"], context["ids"], strict=True):
                    assert (row["model"], row["id"]) == (arm, source_id)
                    assert (row["condition"], row["pattern"]) == axis
                    if source_id.startswith("synthetic-"):
                        assert row["kind"] == "synthetic"
                        continue
                    assert row["kind"] == "photo"
                    entries = samples[arm][source_id]
                    value = row["metrics"]["srgb_psnr"]
                    assert axis not in entries and math.isfinite(value)
                    entries[axis] = value
        assert len({a for a, _ in axes}) == 7 and len({b for _, b in axes}) == 4
        overall = result["summaries"]["photo"]["overall"]
        assert photo["photo_summary"] == overall
        for arm, photos in samples.items():
            assert len(photos) == photo["photo_sources"] == 427
            assert all(set(v) == axes for v in photos.values())
            assert sum(map(len, photos.values())) == photo["observations_per_model"] == 11956
            means[arm] = math.fsum(math.fsum(v.values()) / len(v) for v in photos.values()) / len(photos)
            saved = next(r for r in overall if (r["model"], r["kind"]) == (arm, "photo"))
            measure = saved["metrics"]["srgb_psnr"]
            assert measure["count"] == len(photos)
            assert math.isclose(means[arm], measure["mean"], rel_tol=0, abs_tol=1e-10)
    for point, arm in zip(points, names, strict=True):
        assert point["checkpoint_sha256"] == photo["models"][arm]["checkpoint"]["sha256"]
        for stage in ("known", "unseen"):
            panel = camera["panels"][stage]["overall"][arm]
            assert math.isclose(
                point[f"{stage}_CFA_PSNR"], panel["sensor_psnr"], rel_tol=0, abs_tol=1e-10
            )
        point["photo_srgb_PSNR"] = means[arm]
        point["evaluation_metadata"]["photo"] = {
            "photo_sources": 427,
            "observations_per_model": 11956,
            "conditions": 7,
            "CFAs": 4,
            "canonical_inputs_sha256": photo["canonical_inputs"]["sha256"],
            "precision": "CUDA IEEE FP32",
        }
    return [{
        "path": str(p.relative_to(REPO)),
        "sha256": digest(p),
        "endpoints": [r["endpoint"] for r in points],
        "report": report,
    } for p in (source, archive)]


def collect_redraw_endpoints():
    path = REPO / "docs/results/local-redraw-average-camera-v1/publication.json"
    names = {"individual": ("Draw-wise +512", 512), "mean": ("Mean draw +512", 512)}
    return collect_compact_camera_endpoints(
        path, "local-redraw-average.md", "local-redraw-average", names
    )


def collect_stability_endpoints(mean_parent):
    path = REPO / "docs/results/local-redraw-stability-camera-v1/publication.json"
    names = {
        "mean": ("Mean +320", 320),
        "repeat": ("Repeat +320", 320),
        "repeat-gap": ("Gap +320", 320),
    }
    report = "local-redraw-stability.md"
    points, evidence = collect_compact_camera_endpoints(path, report, "local-redraw-stability", names)
    photo = REPO / "docs/results/local-redraw-stability-primary-v1/publication.json"
    evidence.extend(attach_compact_photo_endpoints(
        [*points, mean_parent], photo, path, (*names, "prior-mean"), report
    ))
    return points, evidence


def collect_wire_response_endpoints():
    path = REPO / "docs/results/local-wire-response-camera-v1/publication.json"
    names = {
        "repeat": ("Repeat control", 320),
        "wire-mean": ("Full wire band", 320),
        "wire-aligned": ("Aligned wire", 320),
    }
    report = "local-wire-response.md"
    points, evidence = collect_compact_camera_endpoints(path, report, "local-wire-response", names)
    photo = REPO / "docs/results/local-wire-response-primary-v1/publication.json"
    evidence.extend(attach_compact_photo_endpoints(points, photo, path, names, report))
    return points, evidence


def collect_continuing_wire_endpoints():
    path = REPO / "docs/results/local-continuing-wire-camera-v1/publication.json"
    names = {
        "wire-aligned": ("Aligned control", 320),
        "strong-gap": ("Continuing wire", 320),
    }
    return collect_compact_camera_endpoints(
        path, "local-continuing-wire.md", "local-continuing-wire", names
    )


def collect_regional_wire_endpoints():
    path = REPO / "docs/results/local-regional-wire-camera-v1/publication.json"
    names = {
        "global-aligned": ("Whole core +1024", 1024),
        "regional-aligned": ("Regional +1024", 1024),
    }
    report = "local-regional-wire-1024.md"
    points, evidence = collect_compact_camera_endpoints(path, report, "local-regional-wire", names)
    photo = REPO / "docs/results/local-regional-wire-primary-v1/publication.json"
    evidence.extend(attach_compact_photo_endpoints(points, photo, path, names, report))
    return points, evidence


def collect_mixed_optics_endpoints():
    path = REPO / "docs/results/local-optical-mixture-camera-v1/publication.json"
    names = {"regional-optical-mix": ("Mixed optics +1024", 1024)}
    report = "local-optical-mixture-1024.md"
    points, evidence = collect_compact_camera_endpoints(path, report, "local-optical-mixture", names)
    photo = REPO / "docs/results/local-optical-mixture-primary-v1/publication.json"
    evidence.extend(attach_compact_photo_endpoints(points, photo, path, names, report))
    return points, evidence


def read_canonical_primary(path):
    result = json.loads(path.read_text())
    archive = path.parent / "primary-rows.jsonl.gz"
    assert digest(archive) == result["observations_sha256"]
    assert (
        result["canonical_sha256"]
        == "64cacba459e09a90eb2727bf85b876f295ab21e13135585cbc501cc7738e3b09"
    )
    assert result["counts"] == {"photo": 11956, "known": 72, "unseen": 90}
    grouped = defaultdict(lambda: defaultdict(list))
    with gzip.open(archive, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            stage = row["stage"]
            key = row["id"] if stage == "photo" else (row["scene"], row["pair"])
            grouped[stage][key].append(
                row["metrics"]["srgb_psnr" if stage == "photo" else "sensor_psnr"]
            )
    for stage, n, size in (("photo", 427, 28), ("known", 8, 9), ("unseen", 10, 9)):
        groups = grouped[stage]
        assert len(groups) == n and all(len(cases) == size for cases in groups.values())
        means = [
            sum(x for x in cases if x is not None) / sum(x is not None for x in cases)
            for cases in groups.values()
        ]
        assert abs(sum(means) / n - result["means"][stage]) < 1e-10
    return result, archive


def collect_packed_research():
    """Check the checkpoint and actual per-observation archive before adding a chart point."""
    directory = REPO / "docs/results/packed-unfolded-v1"
    training = directory / "training.json"
    report = "packed-unfolded-review.md"
    record = json.loads(training.read_text())
    runs = record["models"]
    checkpoints = REPO / record["archive"]["path"]
    assert digest(checkpoints) == record["archive"]["sha256"]
    with tarfile.open(checkpoints, "r:xz") as archive:
        for run in runs.values():
            with archive.extractfile(run["archive_member"]) as weights:
                assert hashlib.file_digest(weights, "sha256").hexdigest() == run["sha256"]
    points, evidence = [], []
    for arm, label in (
        ("packed", "Packed 2k"),
        ("qat", "Packed QAT +6k"),
        ("multiscale", "Packed multiscale +12k"),
        ("flow", "Packed QAT + flow"),
    ):
        endpoint = "packed-unfolded-" + arm
        path = directory / arm / "primary.json"
        result, archive = read_canonical_primary(path)
        evaluated_hash = result["checkpoint"].get("component", result["checkpoint"])["sha256"]
        assert evaluated_hash == runs[arm]["sha256"]
        if arm == "flow":
            assert result["checkpoint"]["sha256"] == runs[arm]["parent_sha256"]
            assert (
                result["checkpoint"]["component"]["steps"] == 2
                and result["checkpoint"]["component"]["alpha"] == 1.0
            )
        point = {
            "version": None,
            "label": label,
            "endpoint": endpoint,
            "step": runs[arm]["step"],
            "checkpoint_sha256": runs[arm]["sha256"],
            "source": str(path.relative_to(directory.parent)),
            "inference_policy": "EMA, CUDA IEEE FP32, exact canonical inputs"
            + (" with static E4M3 Q/DQ" if arm in ("qat", "flow") else ""),
            "report": report,
            "photo_srgb_PSNR": result["means"]["photo"],
            "known_CFA_PSNR": result["means"]["known"],
            "unseen_CFA_PSNR": result["means"]["unseen"],
            "evaluation_metadata": {},
        }
        if arm == "flow":
            point["inference_policy"] += ", composed QAT parent plus 2 full-strength Euler steps"
            point["evaluation_metadata"]["parent_sha256"] = runs[arm]["parent_sha256"]
        for stage in ("known", "unseen", "photo"):
            point["evaluation_metadata"][stage] = {
                "canonical_inputs_sha256": result["canonical_sha256"],
                "observations_per_model": result["counts"][stage],
                "precision": result["precision"],
            }
        points.append(point)
        for file in (path, archive):
            evidence.append(
                {
                    "path": str(file.relative_to(REPO)),
                    "sha256": digest(file),
                    "endpoints": [endpoint],
                    "report": report,
                }
            )
    for file in (training, checkpoints):
        evidence.append(
            {
                "path": str(file.relative_to(REPO)),
                "sha256": digest(file),
                "endpoints": [p["endpoint"] for p in points],
                "report": report,
            }
        )
    return points, evidence


def collect_native_corpus():
    report = "native-corpus-100k.md"
    directory = REPO / "docs/results/native-corpus-100k"
    points, evidence = [], []
    for step in NATIVE_CORPUS_STEPS:
        run = directory / f"step{step:06d}"
        path = run / "primary.json"
        binding = run / "training.json"
        receipt = json.loads(binding.read_text())
        result, rows = read_canonical_primary(path)
        assert result["checkpoint"]["sha256"] == receipt["inference_checkpoint"]["sha256"]
        assert result["checkpoint"]["step"] == receipt["step"] == step
        assert result["checkpoint"]["weights"] == receipt["weights"] == "EMA"
        assert digest(REPO / receipt["recipe"]["path"]) == receipt["recipe"]["sha256"]
        endpoint = f"native-corpus-{step}"
        points.append(
            {
                "version": None,
                "label": f"Native Corpus {step // 1000}k",
                "endpoint": endpoint,
                "step": step,
                "checkpoint_sha256": result["checkpoint"]["sha256"],
                "source": str(path.relative_to(directory.parent)),
                "report": report,
                "inference_policy": "EMA, CUDA IEEE FP32, exact canonical inputs",
                "photo_srgb_PSNR": result["means"]["photo"],
                "known_CFA_PSNR": result["means"]["known"],
                "unseen_CFA_PSNR": result["means"]["unseen"],
                "evaluation_metadata": {
                    stage: {
                        "canonical_inputs_sha256": result["canonical_sha256"],
                        "observations_per_model": count,
                        "precision": result["precision"],
                    }
                    for stage, count in result["counts"].items()
                },
            }
        )
        for file in (path, rows, binding):
            evidence.append(
                {
                    "path": str(file.relative_to(REPO)),
                    "sha256": digest(file),
                    "endpoints": [endpoint],
                    "report": report,
                }
            )
    return points, evidence


CA_ENDPOINTS = {
    "direct-ca-v1": ("Direct CA", "ca-direct-v1.safetensors"),
    "spectral-ca-v1": ("Spectral first", "spectral-ca-v1.safetensors"),
    "spectral-ca-detail-v1": ("Spectral detail", "spectral-ca-detail.safetensors"),
    "spectral-ca-balanced-v1": ("Spectral balanced", "spectral-ca-balanced.safetensors"),
    "spectral-ca-radiance-v1": ("Spectral radiance", "spectral-ca-radiance.safetensors"),
    "spectral-ca-measured-v1": ("Spectral measured color", "spectral-ca-measured.safetensors"),
    "spectral-ca-supported-v2": ("Spectral local support", "spectral-ca-supported.safetensors"),
    "spectral-ca-context-v3": ("Spectral spatial support", "spectral-ca-context.safetensors"),
    "spectral-ca-directional-v4": (
        "Spectral directional risk",
        "spectral-ca-directional.safetensors",
    ),
    "spectral-ca-chromatic-v5": ("Spectral chromatic support", "spectral-ca-chromatic.safetensors"),
    "spectral-ca-boundary-v1": ("Spectral boundary support", "spectral-ca-boundary.safetensors"),
    "ca-optical-inverse-v1": ("Single-view optical inverse", "spectral-ca-optical.safetensors"),
    "ca-optical-joint-v1": ("Joint optical decoder", "spectral-ca-optical-joint.safetensors"),
    "unified-frame-v7": ("Sensor-frame unified DRUNet", "unified-gat-frame.safetensors"),
    "unified-frame-spectrum-v9": ("Green cross-spectrum bottleneck", "unified-gat-spectrum.safetensors"),
    "unified-frame-factorial-v8": ("Unified finite material states", "unified-gat-factorial.safetensors"),
    "unified-physics-v2": ("Unified physics DRUNet", "unified-gat.safetensors"),
    "unified-physics-materials-v2": ("Unified physical materials", "unified-gat-materials.safetensors"),
    "unified-physics-calibrated-v3": ("Unified calibrated DRUNet", "unified-gat-calibrated.safetensors"),
    "unified-physics-wide-v4": ("Unified wide-context DRUNet", "unified-gat-wide.safetensors"),
    "unified-physics-geometry-v5": ("Unified Bayer-geometry DRUNet", "unified-gat-geometry.safetensors"),
    "unified-physics-repeats-v6": ("Unified independent sensor repeats", "unified-gat-repeats.safetensors"),
}


def collect_direct_ca(endpoint="direct-ca-v1"):
    label, filename = CA_ENDPOINTS[endpoint]
    frame = endpoint.startswith("unified-frame-")
    factorial = endpoint == "unified-frame-factorial-v8"
    spectrum = endpoint == "unified-frame-spectrum-v9"
    unified = frame or endpoint.startswith("unified-physics-")
    spectral = not unified and endpoint != "direct-ca-v1"
    directory = REPO / "docs/results" / endpoint
    measured = endpoint == "spectral-ca-measured-v1"
    record_name = {"spectral-ca-measured-v1": "policy.json", "spectral-ca-boundary-v1": "composition.json"}
    training = directory / record_name.get(endpoint, "training.json")
    receipt = json.loads(training.read_text())
    path = directory / "primary.json"
    result, rows = read_canonical_primary(path)
    weights = REPO / "src/demosaic/weights" / filename
    if spectral:
        # The component is tied to this historical Quality export even if the
        # general recommendation or release manifest changes in a later study.
        from safetensors import safe_open

        optical = json.loads((directory / "optical.json").read_text())
        with safe_open(weights, framework="np") as file:
            assert (
                file.metadata()["parent"] == receipt["parent"] == optical["quality_control_sha256"]
            )
        parents = {
            "spectral-ca-detail-v1": "spectral-ca-v1",
            "spectral-ca-balanced-v1": "spectral-ca-detail-v1",
            "spectral-ca-radiance-v1": "spectral-ca-balanced-v1",
            "spectral-ca-measured-v1": "spectral-ca-radiance-v1",
            "spectral-ca-supported-v2": "spectral-ca-measured-v1",
            "spectral-ca-context-v3": "spectral-ca-supported-v2",
            "spectral-ca-directional-v4": "spectral-ca-context-v3",
            "spectral-ca-chromatic-v5": "spectral-ca-directional-v4",
            "ca-optical-inverse-v1": "spectral-ca-boundary-v1",
            "ca-optical-joint-v1": "ca-optical-inverse-v1",
        }
        if endpoint in parents:
            parent_weights = weights.with_name(CA_ENDPOINTS[parents[endpoint]][1])
            assert digest(parent_weights) == receipt["parent_component_sha256"]
    assert result["checkpoint"]["sha256"] == receipt["checkpoint_sha256"] == digest(weights)
    assert result["checkpoint"]["step"] == receipt["updates"]
    assert result["checkpoint"]["weights"] == receipt["weights"] == "EMA"
    report = "comparisons/spectral-ca/README.md" if spectral else "comparisons/direct-ca/README.md"
    policy = "EMA, CUDA IEEE FP32, zero supplied CA on canonical inputs"
    if endpoint == "spectral-ca-detail-v1":
        policy = "EMA with calibrated modulation, CUDA IEEE FP32, zero supplied CA on canonical inputs"
    if endpoint in (
        "spectral-ca-supported-v2",
        "spectral-ca-context-v3",
        "spectral-ca-directional-v4",
        "spectral-ca-chromatic-v5",
    ):
        report = "comparisons/spectral-support/README.md"
        views = 2 if endpoint in ("spectral-ca-context-v3", "spectral-ca-chromatic-v5") else 1
        policy = f"EMA, CUDA IEEE FP32, {views} residual view(s), zero supplied CA"
    if endpoint == "spectral-ca-boundary-v1":
        report = "comparisons/spectral-boundary/README.md"
        policy = "Composed EMA weights, finite boundary likelihood, two residual views, CUDA IEEE FP32, zero supplied CA"
    if endpoint in ("ca-optical-inverse-v1", "ca-optical-joint-v1"):
        report = "comparisons/ca-optical-inverse/README.md"
        policy = "EMA, single residual view, detector forward/adjoint, CUDA IEEE FP32, no supplied blur or CA"
    if unified:
        from safetensors import safe_open

        teacher = directory.parent / "unified-physics-v2/teacher-initialization.json"
        donor = json.loads(teacher.read_text())["teacher_sha256"]
        fp32 = directory / "training-fp32.json"
        assert json.loads(fp32.read_text())["checkpoint_sha256"] == receipt["fp32_checkpoint_sha256"]
        with safe_open(weights, framework="np") as file:
            assert file.metadata()["donor"] == donor
            if endpoint == "unified-physics-v2":
                assert receipt["warm_start"]["teacher_sha256"] == donor
            assert file.metadata()["source_fp32_ema_sha256"] == receipt["fp32_checkpoint_sha256"]
            if frame:
                assert file.metadata()["coordinates"] == "noise-anchored"
                assert file.metadata()["architecture"] == "FrameUnifiedGAT"
                assert file.metadata()["blind_geometry"] == "sensor-frame-radial"
                if spectrum:
                    assert file.metadata()["bottleneck"] == receipt["bottleneck"] == "green-spectrum"
                if factorial or spectrum:
                    assert file.metadata()["parent_state_sha256"] == receipt["parent_state_sha256"]
                else:
                    assert file.metadata()["parent"] == receipt["parent"]
                    assert file.metadata()["lens_parent"] == receipt["lens_parent"]
            else:
                assert file.metadata()["coordinates"] == "noise-scaled"
                assert file.metadata()["architecture"] == "UnifiedPhysicsGAT"
            if endpoint in ("unified-physics-geometry-v5", "unified-physics-repeats-v6"):
                assert file.metadata()["blind_geometry"] == receipt["blind_geometry"] == "bayer-gradients"
        continuation_parents = {
            "unified-physics-calibrated-v3": "unified-physics-v2",
            "unified-physics-wide-v4": "unified-physics-calibrated-v3",
            "unified-frame-v7": "unified-physics-wide-v4",
            "unified-physics-geometry-v5": "unified-physics-calibrated-v3",
            "unified-physics-repeats-v6": "unified-physics-calibrated-v3",
        }
        if endpoint == "unified-physics-v2":
            assert receipt["parent"] == "Quality DRUNet warm start"
            ancestry = directory / "teacher-observations.json"
        elif factorial or spectrum:
            ancestry = directory.parent / "unified-frame-v7/training-source.tar.gz"
        elif endpoint in continuation_parents:
            parent = continuation_parents[endpoint]
            ancestry = directory.parent / parent / "training-fp32.json"
            original = json.loads(ancestry.read_text())
            assert receipt["parent"] == original["checkpoint_sha256"]
        else:
            ancestry = directory.parent / "unified-physics-v2/colab-handoff.json"
            handoff = json.loads(ancestry.read_text())
            assert receipt["parent_state_sha256"] == handoff["sha256"]

        report = "comparisons/unified-physics/README.md"
        policy = "Full-resolution EMA DRUNet in signed GAT, CUDA IEEE FP32, internally estimated CA and blur"
    if endpoint in ("unified-physics-geometry-v5", "unified-physics-repeats-v6"):
        policy += ", differential registration on the original Bayer measurements"
    if frame:
        report = "comparisons/unified-frame/README.md"
        policy = "Noise-anchored signed GAT, EMA, CUDA IEEE FP32, blind local optics on isolated canonical patches"
        launch = directory / "launch.json"
        sources = directory / "training-source.tar.gz"
        recipe = json.loads(launch.read_text())
        frame_evidence = [launch, sources]
        if spectrum:
            report = "comparisons/unified-frame/spectrum.md"
            assert digest(ancestry) == recipe["original_source_sha256"]
            assert digest(sources) == recipe["source_archive_sha256"]
            assert receipt["parent_state_sha256"] == recipe["parent_state_sha256"]
            assert recipe["trajectory_end"] == receipt["trajectory_step"] == 64000
            handoff = directory / "handoff.json"
            assert json.loads(handoff.read_text())["parent_state_sha256"] == recipe["parent_state_sha256"]
            parent_path = directory / "controls/parent-33000/primary.json"
            matched_path = directory.parent / "unified-frame-v7/primary.json"
            parent, parent_rows = read_canonical_primary(parent_path)
            matched, matched_rows = read_canonical_primary(matched_path)
            assert matched["canonical_sha256"] == parent["canonical_sha256"] == result["canonical_sha256"]
            assert matched["checkpoint"]["step"] == recipe["trajectory_end"]
            assert parent["checkpoint"]["step"] == recipe["parent_trajectory_step"]
            assert parent["checkpoint"]["sha256"] == recipe["parent_ema_sha256"]
            assert matched["checkpoint"]["sha256"] == json.loads((matched_path.parent / "training.json").read_text())["checkpoint_sha256"]
            frame_evidence.extend([handoff, parent_path, parent_rows, matched_path, matched_rows])
        elif factorial:
            report = "comparisons/unified-frame/factorial.md"
            assert digest(ancestry) == recipe["trajectory_source_archive_sha256"]
            assert digest(sources) == recipe["training_source_sha256"]
            assert receipt["parent_state_sha256"] == recipe["endpoints"]["parent"]["optimizer_sha256"]
            for key, folder in (("parent", "parent-9000"), ("control", "continuation-13000")):
                control_file = directory / "controls" / folder / "primary.json"
                control, control_rows = read_canonical_primary(control_file)
                binding = recipe["endpoints"][key]
                assert control["checkpoint"]["sha256"] == binding["fp16_ema_sha256"]
                assert control["checkpoint"]["step"] == binding["trajectory_step"]
                assert control["canonical_sha256"] == result["canonical_sha256"]
                frame_evidence.extend([control_file, control_rows])
        else:
            lens_ancestry = directory.parent / "unified-physics-geometry-v5/training-fp32.json"
            assert json.loads(lens_ancestry.read_text())["checkpoint_sha256"] == receipt["lens_parent"]
            assert digest(sources) == recipe["source_archive_sha256"]
            assert recipe["trunk"] == receipt["parent"] and recipe["lens"] == receipt["lens_parent"]
            frame_evidence.append(lens_ancestry)
    if measured:
        policy = "Radiance EMA, measured-site color estimate, CUDA IEEE FP32, zero supplied CA"
    point = {
        "version": None,
        "label": label,
        "endpoint": endpoint,
        "step": receipt["updates"],
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "source": str(path.relative_to(directory.parent)),
        "report": report,
        "inference_policy": policy,
        "photo_srgb_PSNR": result["means"]["photo"],
        "known_CFA_PSNR": result["means"]["known"],
        "unseen_CFA_PSNR": result["means"]["unseen"],
        "evaluation_metadata": {
            stage: {
                "canonical_inputs_sha256": result["canonical_sha256"],
                "observations_per_model": count,
                "precision": result["precision"],
            }
            for stage, count in result["counts"].items()
        },
    }
    evidence_paths = [training, path, rows, weights]
    if spectral or unified:
        evidence_paths.append(directory / "optical.json")
    if unified:
        evidence_paths.extend([teacher, fp32, ancestry])
    if frame:
        evidence_paths.extend(frame_evidence)
    if endpoint in (
        "spectral-ca-directional-v4",
        "spectral-ca-chromatic-v5",
        "spectral-ca-boundary-v1",
        "ca-optical-inverse-v1",
        "ca-optical-joint-v1",
    ):
        direct_weights = weights.with_name(CA_ENDPOINTS["direct-ca-v1"][1])
        assert digest(direct_weights) == receipt["direct_inverse_sha256"]
        evidence_paths.append(direct_weights)
    if endpoint == "spectral-ca-chromatic-v5":
        photographic_weights = weights.with_name(CA_ENDPOINTS["spectral-ca-context-v3"][1])
        assert digest(photographic_weights) == receipt["photographic_component_sha256"]
        evidence_paths.append(photographic_weights)
    if endpoint == "spectral-ca-boundary-v1":
        for source_name in ("context", "directional", "chromatic"):
            component = weights.with_name(f"spectral-ca-{source_name}.safetensors")
            assert digest(component) == receipt["sources"][source_name + "_source_sha256"]
            evidence_paths.append(component)
    evidence = [
        {
            "path": str(file.relative_to(REPO)),
            "sha256": digest(file),
            "endpoints": [endpoint],
            "report": report,
        }
        for file in evidence_paths
    ]
    return [point], evidence


def collect_native_sensor(endpoint, *, original_weights=False):
    label, report = NATIVE_SENSOR_ENDPOINTS[endpoint]
    directory = REPO / "docs/results" / endpoint
    training, checkpoint = (directory / n for n in ("training.json", "checkpoint.json"))
    run, bound = (json.loads(p.read_text()) for p in (training, checkpoint))
    primary = directory / "primary.json"
    result, rows = read_canonical_primary(primary)
    sources = directory / "training-source.tar.xz"
    fixed = directory / "fixed-run.json"
    native = json.loads(fixed.read_text())
    inspected = bound["checkpoint_sha256"]
    assert run["experiment"] == endpoint
    assert inspected == run["checkpoint_sha256"] == native["checkpoint_sha256"]
    assert result["checkpoint"]["sha256"] == inspected
    assert int(bound["metadata"]["step"]) == run["step"] == result["checkpoint"]["step"]
    metadata = bound["metadata"]
    kind = metadata["weights"]
    assert kind == result["checkpoint"]["weights"]
    extra_sources = []
    policy = "Standalone signed-GAT EMA, blind optics, CUDA IEEE FP32"
    if "partition_parent" in metadata and run["binding"].get("initial") == metadata["partition_parent"]:
        assert metadata["partition_parent"] == run["parent_ema_sha256"]
        policy = "Standalone signed-GAT with EMA-fitted output convolution, blind optics, CUDA IEEE FP32"
    if kind == "EMA with fitted RGB head":
        assert metadata["output_fit_parent"] == run["parent_ema_sha256"]
        assert len(metadata["output_fit_coefficients"]) == 64
        policy = "Standalone signed-GAT with fitted RGB head, blind optics, CUDA IEEE FP32"
    elif kind == "EMA donor initialization" and "noise_covariance_parent" in metadata:
        assert run["step"] == 0 and run["calibration_acquisitions"] == int(metadata["calibrated_acquisitions"])
        assert metadata["noise_covariance_parent"] == run["parent_ema_sha256"] == run["binding"]["parent"]
        assert metadata["noise_covariance_donor"] == run["binding"]["donor"]
        assert metadata["noise_covariance_recipe"] == run["binding"]["program"]
        assert metadata["noise_covariance_control"] == "noise-projection"
        policy = "Standalone signed-GAT with analytically projected EMA filters, blind optics, CUDA IEEE FP32"
    elif kind == "EMA donor initialization" and "svd_program" in metadata:
        study = directory.parent / "unified-compact-readout-controls" / "optics-transfer"
        basis = study / "rank-spectrum.json"
        factors = study / "factor-archive.json"
        assert digest(basis) == run["binding"]["svd"]
        assert digest(factors) == run["binding"]["factor_archive"]
        decomposition = json.loads(basis.read_text())
        packing = json.loads(factors.read_text())
        assert decomposition["models"] == [run["parent_ema_sha256"], run["donor_ema_sha256"]]
        assert metadata["backbone_donor"] == decomposition["models"][0]
        assert metadata["update_donor"] == decomposition["models"][1]
        assert metadata["svd_program"] == decomposition["generator"] == digest(study / "measure.py")
        assert int(metadata["rank"]) == run["binding"]["rank"] == 4
        assert decomposition["levels"]["4"]["weight"] == packing["merged_weight"] == inspected
        assert packing["sha256"] == bound["factor_sha256"] and packing["max_parameter_error"] == 0
        assert run["examples"] == run["step"] == 0
        extra_sources.extend([basis, factors, study / "measure.py"])
        policy = "Single signed-GAT backbone with the fixed rank-four trained weight change, blind optics, CUDA IEEE FP32"
    elif kind == "EMA" and "residual_widths" in metadata:
        assert metadata["channel_distillation_parent"] == run["parent_ema_sha256"] == run["binding"]["teacher"]
        assert metadata["channel_student_initialization"] == run["binding"]["initial"]
        assert metadata["channel_distillation_recipe"] == run["binding"]["program"]
        fit_path = directory / "fit.json"
        assert digest(fit_path) == run["binding"]["calibration"]
        extra_sources.append(fit_path)
        proposals = json.loads(fit_path.read_text())["proposals"]
        selected = next(v for v in proposals if v["label"] == run["binding"]["selection"])
        assert selected["sha256"] == run["initialization_sha256"]
        assert json.loads(metadata["residual_widths"]) == selected["widths"]
        policy = "Standalone distilled signed-GAT EMA with narrower hidden convolutions, blind optics, CUDA IEEE FP32"
    elif kind == "EMA of measured camera conditioning":
        policy = "Circular-pupil EMA with fitted internal conditioning table, blind optics, CUDA IEEE FP32"
    elif kind == "EMA with fitted stage mixture":
        assert metadata["stage_fit_parent"] == run["parent_ema_sha256"]
        assert json.loads(metadata["stage_fit_sources"]) == run["binding"]["donors"]
        assert json.loads(metadata["stage_fit_coefficients"]) == run["coefficients"]
        policy = "Standalone signed-GAT with fitted decoder weights, blind optics, CUDA IEEE FP32"
    elif metadata.get("architecture") == "NativeSensorBackbone":
        recipe = run["recipe"]
        measured = result["checkpoint"]
        assert kind == "EMA" and measured["backbone"] == metadata["backbone"] == recipe["family"]
        assert measured["donor_sha256"] == metadata["donor"] == recipe["donor"] == run["initialization_donor_sha256"]
        assert measured["recipe_sha256"] == metadata["recipe"] == hashlib.sha256(
            (json.dumps(recipe, indent=2) + "\n").encode()
        ).hexdigest()
        assert bound["inference_policy"]["primary"] == "CUDA IEEE FP32, one exposure, zero lens prior"
        evidence = {"updates.jsonl.gz": run["compressed_updates_sha256"]}
        for archive in run["source_archives"].values():
            evidence[archive["file"]] = archive["sha256"]
        evidence.update({path: sha for sha, path in run.get("forward_batch_evidence", {}).items()})
        if "rgb_initialization" in run:
            evidence[run["rgb_initialization"]["fit"]] = recipe["headfit_sha256"]
            evidence[run["rgb_initialization"]["weights"]] = recipe["head_weight_sha256"]
        for filename, expected in evidence.items():
            path = directory / filename
            assert digest(path) == expected
            if path != sources:
                extra_sources.append(path)
        policy = f"Standalone signed-GAT {metadata['backbone']} EMA, zero lens prior, CUDA IEEE FP32"
    else:
        assert kind == "EMA"
    assert len(native["cases"]) == 37
    if kind == "EMA of measured camera conditioning":
        study = directory.parent / "unified-local-evidence"
        sources = study / "source.tar.xz"
        parent = directory.parent / "circular-pupil-576" / "checkpoint.json"
        assert json.loads(parent.read_text())["checkpoint_sha256"] == metadata["parent"]
        assert run["parent_ema_sha256"] == run["binding"]["checkpoint"] == metadata["parent"]
        assert metadata["state_sha256"] == run["state"] == bound["optimizer_sha256"]
        fit = json.loads((study / "fit.json").read_text())
        assert all(run[key] == value for key, value in fit.items())
        assert run["arm"] == {"exposure-conditioned-384": 3, "green-evidence-384": 7}[endpoint]
        assert digest(sources) == bound["training_source_sha256"] == run["binding"]["source"]
        assert digest(study / "replay.py") == metadata["runner"] == bound["replay_sha256"]
        assert digest(study / "conditioning.py") == metadata["conditioning"] == run["binding"]["conditioning"]
        assert digest(study / "fit.py") == run["binding"]["program"]
        with tarfile.open(sources) as archive:
            for name in ("conditioning.py", "fit.py"):
                source = archive.extractfile("local-evidence/" + name)
                assert hashlib.sha256(source.read()).hexdigest() == digest(study / name)
        extra_sources.extend([parent, study / "fit.json", study / "fit.py", study / "conditioning.py", study / "replay.py"])
    else:
        assert run["examples"] == sum(run["counts"].values())
        assert digest(training) == bound["training_receipt_sha256"]
        assert digest(sources) == bound["training_source_sha256"]
        with tarfile.open(sources) as file:
            expected = run["binding"]["sources"]
            code = {}
            for member in file.getmembers():
                if not member.isfile():
                    continue
                name = member.name if member.name in expected else Path(member.name).name
                assert name not in code
                code[name] = hashlib.sha256(file.extractfile(member).read()).hexdigest()
        assert code == run["binding"]["sources"]
    if endpoint == "cfa-joint-6000":
        complete = directory / "complete-training-source.tar.xz"
        parent = directory.parent / "circular-pupil-576" / "checkpoint.json"
        assert json.loads(parent.read_text())["checkpoint_sha256"] == run["parent_ema_sha256"] == bound["parent"]
        assert digest(complete) == bound["complete_source_sha256"]
        assert run["binding"]["crossed_cfa"] == "four physical Bayer patterns with two independent readouts"
        with tarfile.open(complete) as archive:
            source = archive.extractfile("scripts/cfa_repeat_training.py")
            assert hashlib.sha256(source.read()).hexdigest() == run["binding"]["sources"]["cfa_repeat_training.py"]
        extra_sources.extend([parent, complete])
    if original_weights:
        assert digest(Path(bound["archive"])) == inspected
    point = {
        "version": None, "endpoint": endpoint, "label": label, "step": run["step"],
        "checkpoint_sha256": inspected, "source": str(primary.relative_to(directory.parent)),
        "report": report, "inference_policy": policy,
        "photo_srgb_PSNR": result["means"]["photo"], "known_CFA_PSNR": result["means"]["known"],
        "unseen_CFA_PSNR": result["means"]["unseen"],
        "evaluation_metadata": {
            stage: {"canonical_inputs_sha256": result["canonical_sha256"],
                    "observations_per_model": count, "precision": result["precision"]}
            for stage,count in result["counts"].items()
        },
    }
    evidence = [{"path": str(p.relative_to(REPO)), "sha256": digest(p), "endpoints": [endpoint],
                 "report": report} for p in (primary,rows,training,checkpoint,sources,fixed,*extra_sources)]
    return [point], evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-sources",
        action="store_true",
        help="Recollect archived report references (requires the original local archives).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="History JSON in docs/results; defaults to the current registry, with the historical seed as fallback.",
    )
    parser.add_argument(
        "--preferred-version",
        type=int,
        help="Explicit documented recommendation while an active run pins an older selector.",
    )
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    registry_dir = REPO / "docs/results"
    destination = registry_dir / f"version-PSNR-history-corpus-v{CORPUS_REGISTRY_VERSION}.json"
    if args.data is not None:
        destination = args.data if args.data.is_absolute() else REPO / args.data
    elif not args.refresh_sources and not destination.exists():
        for version in range(CORPUS_REGISTRY_VERSION - 1, 0, -1):
            previous = registry_dir / f"version-PSNR-history-corpus-v{version}.json"
            if previous.exists():
                if 22 <= version < CORPUS_REGISTRY_VERSION:
                    historical = json.loads(previous.read_text())
                    present = {
                        point["endpoint"] for point in historical["points"] if "endpoint" in point
                    }
                    for endpoint in CA_ENDPOINTS:
                        if endpoint not in present:
                            new_points, new_sources = collect_direct_ca(endpoint)
                            historical["points"].extend(new_points)
                            historical["sources"].extend(new_sources)
                    for endpoint in (e for e in NATIVE_SENSOR_ENDPOINTS if e not in present):
                        new_points, new_sources = collect_native_sensor(endpoint)
                        historical["points"].extend(new_points)
                        historical["sources"].extend(new_sources)
                    historical["coverage_note"] = COVERAGE_NOTE
                    destination.write_text(json.dumps(historical, indent=2, allow_nan=False) + "\n")
                else:
                    destination = previous
                break
        else:
            destination = registry_dir / "version-PSNR-history-v131-current-v1.json"
            if not destination.exists():
                destination = registry_dir / "version-PSNR-history.json"
    if destination.resolve().parent != (REPO / "docs/results").resolve():
        parser.error("--data must name a JSON in this repository's docs/results directory")
    if destination.suffix != ".json":
        parser.error("--data must name a JSON file")
    selection = json.loads(MODEL_SELECTION.read_text())
    if args.refresh_sources:
        points, evidence = collect()
        corpus_points, corpus_evidence = collect_corpus_endpoints()
        points.extend(corpus_points)
        evidence.extend(corpus_evidence)
        scene_points, scene_evidence = collect_expanded_scene_endpoints()
        points.extend(scene_points)
        evidence.extend(scene_evidence)
        bridge_points, bridge_evidence = collect_near_adc_endpoints()
        points.extend(bridge_points)
        evidence.extend(bridge_evidence)
        fixed_points, fixed_evidence = collect_compact_scene_endpoints()
        points.extend(fixed_points)
        evidence.extend(fixed_evidence)
        redraw_points, redraw_evidence = collect_redraw_endpoints()
        points.extend(redraw_points)
        evidence.extend(redraw_evidence)
        mean_parent = next(p for p in redraw_points if p["endpoint"] == "local-redraw-average-mean")
        stability_points, stability_evidence = collect_stability_endpoints(mean_parent)
        points.extend(stability_points)
        evidence.extend(stability_evidence)
        wire_points, wire_evidence = collect_wire_response_endpoints()
        points.extend(wire_points)
        evidence.extend(wire_evidence)
        continuing_points, continuing_evidence = collect_continuing_wire_endpoints()
        points.extend(continuing_points)
        evidence.extend(continuing_evidence)
        regional_points, regional_evidence = collect_regional_wire_endpoints()
        points.extend(regional_points)
        evidence.extend(regional_evidence)
        optical_points, optical_evidence = collect_mixed_optics_endpoints()
        points.extend(optical_points)
        evidence.extend(optical_evidence)
        packed_points, packed_evidence = collect_packed_research()
        points.extend(packed_points)
        evidence.extend(packed_evidence)
        native_points, native_evidence = collect_native_corpus()
        points.extend(native_points)
        evidence.extend(native_evidence)
        for endpoint in CA_ENDPOINTS:
            direct_points, direct_evidence = collect_direct_ca(endpoint)
            points.extend(direct_points)
            evidence.extend(direct_evidence)
        for endpoint in NATIVE_SENSOR_ENDPOINTS:
            new_points, new_sources = collect_native_sensor(endpoint, original_weights=True)
            points.extend(new_points)
            evidence.extend(new_sources)
        label = endpoint_label(working_reference(points, selection, args.preferred_version))
        result = {
            "coverage_note": COVERAGE_NOTE,
            "description": "Selected fixed primary endpoints, chosen by study scope, never by highest score. Each plotted metric has a completed primary panel; pending metrics remain blank. Version numbers are experiment labels; architectures, data, initialization, training budgets and recorded compute precision differ. This is descriptive history, not a controlled ranking or training curve. Missing versions lack a selected comparable primary report here.",
            "panels": {
                "photo_srgb_PSNR": "427 fixed photos, seven noise/exposure conditions, four CFAs; source-balanced sRGB PSNR",
                "known_CFA_PSNR": "4 scenes/8 pairs/72 crops, scene-balanced measured-CFA PSNR",
                "unseen_CFA_PSNR": "5 scenes/10 pairs/90 crops, scene-balanced measured-CFA PSNR",
            },
            "working_reference": f"{label} is the working quality reference; V43 is a historical comparator",
            "model_selection": {
                "path": "configs/current-model.json",
                "sha256": digest(MODEL_SELECTION),
                "preferred_version": selection["preferred_version"],
                "preferred_endpoint": selection.get("preferred_endpoint"),
                "explicit_recommendation_override": args.preferred_version,
            },
            "sources": evidence,
            "points": points,
        }
        destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        result = json.loads(destination.read_text())
        points, evidence = result["points"], result["sources"]
        archived = result.get("model_selection")
        if archived and archived["sha256"] != digest(MODEL_SELECTION):
            # Render a historical registry using the reference it actually recorded.
            selection = archived
    latest = max(p["version"] for p in points if p["version"] is not None)
    named = [p for p in points if p["version"] is None]
    for index, p in enumerate(named, 1):
        p["plot_position"] = latest + 8 * index
    for field in METRICS.values():
        metric_points(points, field)
    columns = [
        "version",
        *(["label"] if named else []),
        "endpoint",
        "checkpoint_sha256",
        "inference_policy",
        *METRICS.values(),
        "report",
        "source",
    ]
    with destination.with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    chart_width = max(11, 8 + 0.34 * len(named))
    fig, axes = plt.subplots(2, 2, figsize=(chart_width, 7.6), sharex=True, layout="constrained")
    ticks = [32, 43, 63, 72, 78, 84, 92]
    if latest - ticks[-1] < 5:
        ticks[-1] = latest
    else:
        ticks.append(latest)
    tick_labels = [str(x) for x in ticks]
    ticks.extend(p["plot_position"] for p in named)
    tick_labels.extend(p["label"].removeprefix("Corpus ") for p in named)
    reference = working_reference(points, selection, args.preferred_version)
    label = endpoint_label(reference)
    preferred = reference.get("plot_position", reference["version"])
    assert all(field in reference for field in METRICS.values()), "Reference panels are incomplete"
    for row in range(2):
        shown = (
            points
            if row == 0
            else [
                p
                for p in points
                if p["version"] not in (72, 73)
                and p["endpoint"] not in NATIVE_SENSOR_ENDPOINTS
                and not p["endpoint"].startswith(("packed-unfolded-", "direct-ca-", "spectral-ca-", "ca-optical-", "unified-physics-", "unified-frame-", "native-frame-", "packed-sensor-", "packed-parent-", "packed-camera-", "packed-prox-", "prox-only-", "camera-stem-", "calibrated-camera-"))
            ]
        )
        photo, camera = axes[row]
        photo.scatter(*metric_points(shown, "photo_srgb_PSNR"), c="#2563a6", s=24)
        photo.axhline(
            reference["photo_srgb_PSNR"],
            color="#d98b14",
            linewidth=1,
            linestyle="--",
            label=f"{label} evaluated reference",
        )
        photo.scatter(
            [preferred],
            [reference["photo_srgb_PSNR"]],
            marker="*",
            c="#d98b14",
            edgecolors="#8c5a08",
            s=150,
            zorder=5,
        )
        photo.set_ylabel("Photo sRGB PSNR (dB)")
        for field, color, marker, title in [
            ("known_CFA_PSNR", "#2563a6", "o", "Known: 4 scenes"),
            ("unseen_CFA_PSNR", "#7c4c9c", "s", "Unseen: 5 scenes"),
        ]:
            camera.scatter(*metric_points(shown, field), c=color, marker=marker, s=23, label=title)
            camera.axhline(reference[field], color=color, linewidth=0.8, linestyle="--", alpha=0.6)
        camera.set_ylabel("Measured-CFA PSNR (dB)")
        for axis in (photo, camera):
            axis.axvline(preferred, color="#d98b14", linewidth=1, alpha=0.5)
            if named:
                axis.axvline(latest + 4, color="#a1aab5", linewidth=0.75, linestyle=":")
                axis.tick_params(axis="x", labelsize=9)
            axis.grid(axis="y", color="#dce2e8", linewidth=0.6)
            axis.legend(loc="best", frameon=False, fontsize=8)
            axis.set_xticks(ticks, tick_labels)
            if len(named) > 2:
                for tick in axis.get_xticklabels():
                    tick.set_rotation(55 if len(named) > 20 else 40)
                    tick.set_ha("right")
                    tick.set_rotation_mode("anchor")
        highlighted = (
            [43, preferred, 72, 92, latest] if row == 0 else [34, 43, 63, preferred, 92, latest]
        )
        for version in dict.fromkeys(highlighted):
            p = next(r for r in shown if r.get("plot_position", r["version"]) == version)
            if "photo_srgb_PSNR" not in p:
                continue
            offset, alignment = (0, 7), "center"
            if p is reference and p["version"] is None:
                offset, alignment = (6, -16), "left"
            elif 0 < latest - preferred <= 15:
                if version == preferred:
                    offset, alignment = (5, -20), "left"
                elif version == latest and not named:
                    offset, alignment = (12, 6), "left"
            photo.annotate(
                endpoint_label(p)
                + (" (ADC)" if p.get("inference_policy") == "ADC-only CFA projection" else ""),
                (version, p["photo_srgb_PSNR"]),
                xytext=offset,
                textcoords="offset points",
                ha=alignment,
                fontsize=8,
            )
    axes[0, 0].set_title(
        f"Photo: {len(metric_points(points, 'photo_srgb_PSNR')[0])} completed endpoints",
        loc="left",
        fontsize=11,
    )
    axes[0, 1].set_title(
        f"Measured CFA: {len(metric_points(points, 'known_CFA_PSNR')[0])} known / "
        f"{len(metric_points(points, 'unseen_CFA_PSNR')[0])} unseen endpoints",
        loc="left",
        fontsize=10,
    )
    axes[1, 0].set_title("Mature RGB models: closer view", loc="left", fontsize=11)
    axes[1, 1].set_title(
        "Camera detail for the mature RGB families", loc="left", fontsize=10
    )
    for axis in axes[1]:
        axis.set_xlabel(
            "Model version or training endpoint"
            if named
            else "Model version (unequal training budgets)"
        )
    fig.suptitle("PSNR by model endpoint" if named else "PSNR by model version", fontsize=15)
    fig.supxlabel(
        f"Evaluated reference: {label}. Pending metrics are omitted. (ADC) marks ADC-only sample projection.\nTraining budgets/data differ. Full values and provenance: CSV/JSON.",
        fontsize=9,
        color="#4b5563",
    )
    for extension in ("png", "svg", "pdf"):
        fig.savefig(REPO / "docs/images" / ("version-PSNR-history." + extension), dpi=160)
    svg = REPO / "docs/images/version-PSNR-history.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    rows = [
        "| Version / endpoint | Photo sRGB | Known CFA | Unseen CFA | Report |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for p in points:
        photo_value, known_value, unseen_value = [
            metric_text(p, field) for field in METRICS.values()
        ]
        label = endpoint_label(p)
        endpoint = f"{label} / {p['endpoint']}" if p["version"] is not None else label
        rows.append(
            f"| {endpoint} | {photo_value} | {known_value} | {unseen_value} | [Review]({p['report']}) |"
        )
    original = next(p for p in points if p["version"] == 43)
    pending_photo = [p for p in points if "photo_srgb_PSNR" not in p]
    pending_note = ""
    if pending_photo:
        pending_note = (
            "\n\nCompleted camera panels with pending full-photo results: "
            + ", ".join(f"[{endpoint_label(p)}]({p['report']})" for p in pending_photo)
            + ". Selected material means are not substituted for full427 scores."
        )
    data_link = destination.relative_to(REPO / "docs").as_posix()
    csv_link = destination.with_suffix(".csv").relative_to(REPO / "docs").as_posix()
    (REPO / "docs/performance-history.md").write_text(
        f"# PSNR history\n\n{endpoint_label(reference)} is the working quality reference, with "
        f"{reference['photo_srgb_PSNR']:.5f} dB photographic PSNR and "
        f"{reference['known_CFA_PSNR']:.5f}/{reference['unseen_CFA_PSNR']:.5f} dB "
        f"known/unseen measured-CFA PSNR. Its photographic change from V43 is "
        f"+{reference['photo_srgb_PSNR'] - original['photo_srgb_PSNR']:.2f} dB. "
        "Training histories differ; current strengths, tradeoffs and native comparisons "
        "are in the [model guide](current-model.md). A version names an experiment, "
        "not a training step.\n\n"
        + result.get("coverage_note", "")
        + "\n\n![PSNR versus model version](images/version-PSNR-history.png)\n\n"
        + result["description"]
        + pending_note
        + f" Camera references are measured CFA samples; independently demosaiced RGB references are not exact GT. Small camera panels have scene uncertainty. The plot describes checkpoints with unequal budgets and data; use the linked comparisons to assess particular gains and weaknesses. Dashed lines show {endpoint_label(reference)}'s measured means. There are {len(metric_points(points, 'photo_srgb_PSNR')[0])} completed photo endpoints and {len(metric_points(points, 'known_CFA_PSNR')[0])}/{len(metric_points(points, 'unseen_CFA_PSNR')[0])} known/unseen camera endpoints. The upper panels show all evaluated families. The lower panels magnify the established RGB families, excluding V72/V73 and the packed-Bayer, Direct CA, Spectral CA and standalone signed-GAT families.\n\nAll photo points use the full fixed427-source panel, seven conditions and four CFAs. Known/unseen points balance captures within scenes, then scenes (4/5 scenes,72/90 crops). Precision, checkpoint hashes and per-source results remain in the source reports.\n\nV98/V99 use common ADC-only inference projection; only V99 trained through it. Their original V43/V95 references retain their checkpoint policies. The [completed ADC study](v95-adc-training-quality-review.md) improves ADC color but retains positive-noise color/detail weaknesses. Study-specific statistical gates do not prevent showing progress or choosing a stronger development baseline.\n\n"
        + "\n".join(rows)
        + f"\n\n[CSV]({csv_link}) · [Source records, checkpoint hashes and evaluation metadata]({data_link}) · [SVG](images/version-PSNR-history.svg) · [PDF](images/version-PSNR-history.pdf). Rebuild from the shipped JSON with `source scripts/env.sh` then `.venv/bin/python scripts/plot_version_history.py`; `--refresh-sources` additionally audits and recollects the original local report archives. `--data docs/results/NAME.json` chooses another recorded registry. These figures reuse completed reports and perform no model inference. Native noisy/restored/reference crops remain in each linked review and the README.\n"
    )
    print({"versions": len(points), "source_reports": len(evidence), "data": str(destination)})


if __name__ == "__main__":
    main()

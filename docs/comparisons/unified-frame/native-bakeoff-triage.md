# Warm NAFNet leads the local native-backbone trials

The warm NAFNet later completed 80k. [Final photo and camera panels, native review and 102 MP timing](../../results/native-nafnet-warm-080000/report.md)

At this allocation decision, warm NAFNet received all GB10 optimizer time. At 6,000 updates it reaches 35.928 dB on the fixed 16-photo ordinary-noise subset. The one-block warm NAF-X reaches 33.414 dB at the same update and 34.275 dB at 14,000. Quality scores 37.604 dB on this subset. The leader also resolves more real cab wire contrast than the later hybrid, although both leave isolated dark specks. [Development measurements](../../results/v11-backbone-gate0/development.json) · [Active schedule](../../../configs/native-bakeoff-schedule.json)

## Full photo and camera panels

| Model and update | Active training minutes | 427 photos (dB) | Known cameras (dB) | Unseen cameras (dB) |
| --- | ---: | ---: | ---: | ---: |
| Warm NAFNet 2,000 | 57.2 | 34.446 | 53.734 | 53.703 |
| Asinh NAFNet 2,000 | 59.3 | 34.313 | 53.743 | 53.681 |
| Two-block NAF-X 2,000 | 40.8 | 31.819 | 51.026 | 49.593 |
| One-block warm NAF-X 2,000 | 36.0 | 31.800 | 50.865 | 49.160 |
| One-block warm NAF-X 10,000 | 156.4 | 33.106 | 53.021 | 52.445 |
| Quality | | 37.247 | 54.337 | 53.978 |
| Circular-pupil | | 37.268 | 54.295 | 53.893 |

All numeric endpoints above use the same frozen observations, a zero lens prior and single-exposure CUDA IEEE FP32. Tanh gains 0.134 dB over asinh on photos at 2k. Adding the second hybrid block gains 0.019 dB on photos and 0.433 dB on unseen cameras. Neither 2k architecture variant improved enough to extend its pilot. The 6k and 14k checkpoints have 16-photo development scores and the cab review below. Their full 427-photo panels are pending. [Primary comparison history](../../performance-history.md) · [Original one-block study](native-nafx-2000.md)

Each 2k EMA saw 64,000 examples, and the 10k EMA saw 320,000. The shared stage-one mix comprises 75% QI photos, 15% paired sensor observations, 5% native targets, 3% PixelShift and 2% flats. NAFNet starts from a scaled SIDD head and pretrained trunk. The hybrids transfer deep X-Restormer layers and start their new head from a training-only fit. The two-block and asinh arms completed their separate 2k budgets on the same 80k learning-rate curve. Each receipt gives the checkpoint SHA256, parent initialization, source hashes, update history and inference policy. [Warm NAFNet](../../results/native-nafnet-warm-002000/checkpoint.json) · [Asinh NAFNet](../../results/native-nafnet-asinh-002000/checkpoint.json) · [Two-block NAF-X](../../results/native-nafx-two-002000/checkpoint.json) · [10k warm NAF-X](../../results/native-nafx-warm-010000/checkpoint.json)

## Ochanomizu specks and mesh crossings

I replayed the two DSCF3842 cab regions with the 6k NAFNet and 14k NAF-X using the original sensor grid, embedded radial correction, both noise profiles and the registered +4 EV display. Every original linear output matched its saved crop exactly. A speck here is a connected group whose displayed green channel falls more than 35 codes below its 5 × 5 neighborhood median. The released Quality output had zero by that definition across the four crops.

The diagnostic changed only unusually low negative samples inside a copy of each RAW region. The selection used the RAW alone. A sample qualified if it was over four modeled standard deviations below the median of its 5 × 5 neighborhood on the same Bayer phase. I substituted that median and replayed each checkpoint. Both ROIs measure 160 × 160 native pixels. The standing photos and siblings remain held out.

| Both cab regions combined | Changed Bayer samples | Warm NAFNet 6k specks, original → edited | Warm NAF-X 14k specks, original → edited |
| --- | ---: | ---: | ---: |
| Nominal ISO 6400 | 41 of 51,200 | 33 → 6 | 52 → 18 |
| Station noise fit | 74 of 51,200 | 25 → 0 | 58 → 16 |

A small negative tail in the measured input drives most of the dark specks. The station-profile counts for NAFNet fall to zero under this particular detector. The original models and training data were used for all headline scores. There is no exposure stack here to establish whether individual sensor sites are persistently defective. An appropriate training experiment would measure negative-tail frequencies on independent calibration captures, simulate them in training, and score the unmodified evaluation RAWs. [Native crops, originals and diagnostic copies](../../results/native-bakeoff-triage/cab-specks.png) · [Sensor coordinates, thresholds, noise, exposure and checkpoint hashes](../../results/native-bakeoff-triage/cab-specks.json) · [Replay program](../../../scripts/audit_native_cab_specks.py)

On the original nominal ISO 6400 left crop the 6k NAFNet retains 18.1% and 21.4% of the two ISO 100 reference wire contrasts. On the right it retains 27.9% and 29.9%. The 14k hybrid retains 4.2% / 7.9% and 9.3% / 12.4%. Both remain below the 50% target. The independent ISO 100 reference differs in aperture and exposure. [Both ROIs and both priors](../../results/native-bakeoff-triage/cab-contrast.json) · [6k replay receipt](../../results/native-bakeoff-triage/nafnet-6000-cab.json) · [14k replay receipt](../../results/native-bakeoff-triage/nafx-14000-cab.json) · [Earlier checkpoints, camera JPEGs and ISO 100 reference](../../results/native-bakeoff-triage/fixed/cab.png)

## Other native checks

Warm NAFNet and asinh at 2k preserve more platform fence crossings and leave a smoother sky than two-block NAF-X. On the four exact targets, the NAFNet crops retain cleaner bark and fur. The hybrids show stronger chroma mottling on the Handorf brickwork. On the calibrated plaque, the 2k tanh and asinh NAFNet transitions are 4.02 and 4.05 px. The two-block 2k hybrid gives 4.22 px and the one-block 10k hybrid gives 3.79 px. Circular-pupil still gives 3.12 px. [Platform, fence and foliage](../../results/native-bakeoff-triage/fixed/platform.png) · [Four native exact targets](../../results/native-bakeoff-triage/fixed/exact-targets.png) · [Plaque with camera JPEG](../../results/native-bakeoff-triage/fixed/plaque.png)

At IFC the open sky and painted helipad remain visibly grainier on the two-block 2k hybrid than on either NAFNet. The circular-pupil baseline better preserves the edge of the helipad marking. Across ISO 700, 1600 and 2500 the grid-shift difference is 2.96–3.30 DN16 RMS for the tanh NAFNet and 3.93–4.51 DN16 for the one-block 10k hybrid. All three displays use +4 EV. [ISO 700](../../results/native-bakeoff-triage/fixed/ifc-iso700.png) · [ISO 1600](../../results/native-bakeoff-triage/fixed/ifc-iso1600.png) · [ISO 2500](../../results/native-bakeoff-triage/fixed/ifc-iso2500.png) · [37 native cases and grid-shift measurements](../../results/native-bakeoff-triage/fixed/fixed.json)

Across 512 independent photographs at high gain, repeat SNR trails Quality by 4.94 dB for the 2k warm NAFNet, 4.88 dB for asinh, 7.27 dB for the two-block hybrid and 5.82 dB for the 10k hybrid. [Warm NAFNet](../../results/native-nafnet-warm-002000/confirm-snr.json) · [Asinh](../../results/native-nafnet-asinh-002000/confirm-snr.json) · [Two-block](../../results/native-nafx-two-002000/confirm-snr.json) · [10k hybrid](../../results/native-nafx-warm-010000/confirm-snr.json)

The small simulated-CA boards show noisy CFA, geometrically corrected Quality, the named checkpoint in the Unified GAT column and exact integrated RGB. Each study uses two 96 × 96 native regions at 0 EV, with source, noise and white balance in its receipt. All four models blur the seed pattern at the center of the sunflower. A colored fringe remains on the upright window edges.

| Checkpoint | Native exact-target comparisons | Provenance |
| --- | --- | --- |
| Warm NAFNet 2k | [Sunflower](../../results/native-nafnet-warm-002000/target-1.png) · [Windows](../../results/native-nafnet-warm-002000/target-2.png) | [Receipt](../../results/native-nafnet-warm-002000/triplets.json) |
| Asinh NAFNet 2k | [Sunflower](../../results/native-nafnet-asinh-002000/target-1.png) · [Windows](../../results/native-nafnet-asinh-002000/target-2.png) | [Receipt](../../results/native-nafnet-asinh-002000/triplets.json) |
| Two-block NAF-X 2k | [Sunflower](../../results/native-nafx-two-002000/target-1.png) · [Windows](../../results/native-nafx-two-002000/target-2.png) | [Receipt](../../results/native-nafx-two-002000/triplets.json) |
| Warm NAF-X 10k | [Sunflower](../../results/native-nafx-warm-010000/target-1.png) · [Windows](../../results/native-nafx-warm-010000/target-2.png) | [Receipt](../../results/native-nafx-warm-010000/triplets.json) |

## Paused runs and checkpoint stalls

The scheduler finished the in-flight NAF-X slice at 14,750, then switched to warm NAFNet exclusively. The other resumable steps are original NAFNet 3,834, original NAF-X 7,250, original X-Restormer 172 and warm X-Restormer 104. The two short pilots finished at 2,000. Reviews of already-trained weights can continue between optimizer slices.

Three original and four warm X-Restormer save attempts stopped making progress. Within each recipe the inspected partial files stopped at the same ZIP offset, near 4.29 MB. The two last committed files each passed every ZIP CRC, loaded all 629 AdamW parameter states, and round-tripped all tensors exactly through CPU serialization. This localizes the failure to the live checkpoint path. Its exact cause remains undetermined. The paused runs consume no retry time. [Save observations, archive offsets and committed hashes](../../results/native-bakeoff-triage/checkpoint-writes.json)

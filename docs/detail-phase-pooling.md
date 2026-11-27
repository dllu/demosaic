# Pooling weak-wire amplitude outside the receiving center

## Method

The [local amplitude test](detail-phase-amplitude.md) found 20
stations that accepted the second measured right-cab direction and
zero with evidence for a larger correction. This follow-up keeps the
frequency shortlist, independent exterior witness, local phase fit,
continuation check and delivery taper. It asks whether a longer
measurement can reduce the uncertainty of the local amplitude.

The new measurement uses a tapered footprint in a 96×96 native
window. Its half-axes are 44 and 14 pixels. One arm places the long
axis along the candidate wire, perpendicular to its measured frequency
vector. The spatial control rotates the same footprint by 90°.
Both exclude the entire 32×32 receiving center, use the two Bayer
greens separately, and fit the same dominant and weaker frequencies
as the baseline. The wider fit estimates the signed amplitude along
the phase already supplied by the 64-pixel ring.

The two amplitude estimates are combined by inverse variance on each
green. An exterior measurement participates when it exceeds half a
noise standard deviation and agrees with the center within two
combined standard deviations. The smaller of the two pooled lower
bounds supplies the allowed extension. Each bound subtracts 0.75
standard deviations and stays within 0.25 standard deviations above
its center estimate. The original ring amplitude, cap, center check
and continuation check still bound delivery. The operation only adds to
the earlier allocation. A shifted control moves the fractional extension
by two stations while retaining the same receiving phases and checks.

The implementation check reproduces the earlier measured output to a
tolerance of `1e-16` on deterministic intact and gap controls. Both
footprint masks have zero weight on all 256 receiving samples of each
green lattice. The scalar check tightens a compatible lower bound and
rejects a strong neighboring estimate at an absent center.

## Checkpoints and coverage

All corrections use frozen Local 50k IEEE FP32 EMA, SHA256
`62f4e9ce84075c8df1a254a1889033b5787133e8c98c63e0ec3d174a94734959`.
The comparator uses the previous measured amplitude strength of 0.30.
The earlier validated single nomination retains strength 0.86. The
analytical operators and checkpoints are bound in the
[publication](results/detail-phase-pooling-v1/publication.json).
V120 EMA is the general restoration comparator.

The earlier 24 wire and 20 natural subjects supply the buffered
calibration. The confirmation uses 32 unused wire backgrounds,
including 16 exact weak-strand gaps, and 24 unused natural photos
evenly split by contrast. The preceding 56-source panel is a separate
development replay. The audit checks six earlier confirmation panels,
original component training and calibration, fixed 427-photo sources,
the Local 50k training manifest and 5,000 terminal visits, and 559,808
earlier Corpus 100k photographic visits.

The fixed calibration strengths are **0.30 across** and **0.28 along**.
The operator SHA256 is
`ff931e9c393755b35d470dbc6328c9177276595578c976afc2fbc04c7683ae50`.
The calibration's buffered weak-gap limits for the selected strengths
are +0.0492 and +0.0489 DN16 respectively, below the +0.050 limit.

## Station evidence

The counts below measure increases over the local-only allocation
larger than 0.05 DN16 in either fold, before applying the spatial
continuation check. Station counts overlap within photos.

| Station group | Stations | Across increases allocation | Along increases allocation |
| --- | ---: | ---: | ---: |
| Intact wire | 316 | 29 | 25 |
| True gap | 107 | 7 | 3 |
| Exterior-only weak gap | 107 | 3 | 3 |
| Strong strand only | 512 | 28 | 13 |
| Exact wire flat | 512 | 4 | 3 |

For the planted weak frequency, the local-only operation allocates
amplitude at 83 intact stations. Increases within 0.02344 cycles per
native pixel of that direction occur at 15 stations with the across
aperture and 16 with along. Neither aperture extends an allocation
matching the weak frequency at the overlapping exact-gap stations.
Benchmark RMS still measures all delivered components, including
off-frequency structure and overlap near gap boundaries.

On the 48 earlier exact-background controls, the tests add zero luma
RMS on smooth ramps and less than 0.001 DN16 RMS on every uniform
field. On 16 isolated edges, mean added RMS at the fixed strengths is
0.077 DN16 for local-only, 0.082 across and 0.081 along. Worst additions
are 0.473, 0.473 and 0.441 DN16. Those controls use an exact underlay to
measure only the added correction. The photographic tests use the
actual Local 50k output.

## Fresh source confirmation

Changes are relative to nominal Local 50k. Weak contrast is in percentage
points and errors in linear DN16 RMS.

| Method | Weak contrast | Intact paired error | Continuing strand | Weak gap residue | Exact-flat error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier validated single nomination, 0.86 | +1.037 | −0.135 | +0.004 | +0.038 | +0.015 |
| Measured local amplitude, 0.30 | +0.534 | −0.086 | +0.001 | +0.014 | +0.004 |
| Pool across wire, 0.30 | +0.560 | −0.085 | +0.003 | +0.015 | +0.005 |
| Pool along wire, 0.28 | **+0.570** | −0.102 | +0.003 | +0.013 | +0.004 |
| Shifted pooling, 0.28 | +0.516 | −0.087 | +0.001 | +0.013 | +0.004 |
| Pool across wire, full | +1.868 | −0.206 | +0.010 | +0.052 | +0.020 |
| Pool along wire, full | +2.035 | −0.286 | +0.011 | +0.050 | +0.020 |
| V120 EMA | −1.285 | −1.311 | +3.631 | +0.173 | +1.891 |

At the locks, along-wire pooling gains **0.036 points** [−0.011, +0.098]
over the measured local control. It lowers intact paired error by
0.016 DN16 [−0.035, −0.0004]. Relative to shifting the extra amplitude,
aligning it gains 0.054 points [0.008, 0.113]. On the previous panel,
along gains 0.476 points, across 0.509 and local 0.485. The earlier local
control's replay agrees with the published metrics to within 0.00002
on every wire metric.

At retrospectively matched +1.868 points, along-wire pooling lowers
intact paired error by **0.064 DN16** [−0.126, −0.009] and weak gap error
by **0.007 DN16** [−0.014, −0.0001] versus across. Exact-flat error
falls 0.0023 DN16 [−0.0037, −0.0011], and the continuing-strand interval
spans zero. These are source-bootstrap intervals. On fresh natural
faint and stronger texture, all three amplitude variants change contrast
by less than 0.001 points. The along arm adds less than 0.003 DN16
flat error in either regime and slightly lowers paired error.

![Contrast recovery against exact-flat and true-gap error](assets/detail-phase-pooling-v1/phase-response.png)

## Native exact-target crops

Each triplet shows noisy Malvar, the calibrated along-wire correction on Local
50k EMA, and the exact synthetic target. All cells retain the 160×160 ROI
at query coordinates [48,48]. Shot/read is 0.00128/6.5536e-6. The wire on
Panpanchik's manhole-cover photograph is shown at ×2, the natural stonework
by Diego Delso at ×3.03. The restored wire loses some diagonal contrast and
the masonry loses fine surface texture. The manifest binds the source boxes,
query offsets, licenses, display transforms and checkpoint. [Crop provenance](assets/detail-phase-pooling-v1/manifest.json)

![Held wire on a manhole cover, display ×2](assets/detail-phase-pooling-v1/held-006-triplet.png)

![Held natural stonework, display ×3.03](assets/detail-phase-pooling-v1/held-042-triplet.png)

## Standing GFX100S comparisons

On DSCF3879 at ×4, the smooth sky matches Local 50k exactly. The coarse
fence stays connected, and the thin building supports and softened foliage
look similar across the amplitude methods. For DSCF3842, the nominal shot/read
is 0.00128/6.5536e-6. The transferred DSCF3879 Haar fit is
0.00146358/1.07157e-6. Both left and right cab ROIs retain dark mottling.
The two camera JPEGs and independently demosaiced ISO100 references show
the difference in crossing visibility particularly clearly at ×16.
The separate exposures differ in aperture and timing.

On the nominal right cab, 20 stations have a local allocation for the second
direction. Across-wire pooling extends one of those stations and along-wire
pooling extends zero. Its fitted peak changes from 9.149 DN16 for the local
rule to 9.229 across and 9.076 along at their calibrated strengths. The
slight accuracy gain on the planted wires yields little visible improvement
on this mesh. The confirmed tests cover frozen crop operators. Full-frame
timing and full427/camera scores have not been measured for these operators.

[Sky](assets/detail-phase-pooling-v1/main-overcast-sky-main-overcast-sky-x4.png) ·
[Building](assets/detail-phase-pooling-v1/main-building-detail-main-building-detail-x4.png) ·
[Foliage](assets/detail-phase-pooling-v1/main-foliage-main-foliage-x4.png) ·
[Coarse fence](assets/detail-phase-pooling-v1/main-chain-link-fence-main-chain-link-fence-x4.png)

[Nominal cab, left](assets/detail-phase-pooling-v1/mesh-nominal-fine-green-mesh-left-x16.png) ·
[Nominal cab, right](assets/detail-phase-pooling-v1/mesh-nominal-fine-green-mesh-right-x16.png) ·
[Transferred cab, left](assets/detail-phase-pooling-v1/mesh-profile3879-fine-green-mesh-left-x16.png) ·
[Transferred cab, right](assets/detail-phase-pooling-v1/mesh-profile3879-fine-green-mesh-right-x16.png) ·
[Measurements](results/detail-phase-pooling-v1/summary.json) ·
[Frozen evidence](results/detail-phase-pooling-v1/evidence.tar.xz)

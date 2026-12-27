# Where spatial context helps and hurts RAW reconstruction

December 27, 2026 · [Research](../../research.md) · [Current queue](../../nafnet-detail.md#reconstruction-queue) · [Paired measurements](summary.json)

**First try overlapping channel averages every 32 sensor pixels.** With [Envelope’s 12k EMA](../native-nafnet-envelope-012000/report.md) frozen, 96 px windows reduced the response to a distant change by 57% and sensitivity to a tile shift by 83%. The cost was concentrated in shadows and the control backgrounds. Changing the averaging geometry alone did little right beside a wire ending. I would test a separate local decoder for that problem.

These are CPU FP32 diagnostics. They leave training, inference defaults and the queue unchanged. They do not establish a new model result, native-image improvement, full-panel PSNR or export time.

## Is the trouble in the fine or the deep layers?

Both contribute. [Earlier tests](../../../diary/2026-12-27-11-04-23-nafnet-pooling-probe.md) changed the pooling width and stride together. Here the fine group covers full, half and quarter resolution, including corresponding decoders. The deep group covers eighth and sixteenth resolution and the remaining decoder. Widths below are in sensor pixels. Disjoint windows use their width as the stride. Overlapping windows exclude padding from the mean. All use the existing bilinear interpolation of channel weights.

| Fine / deep width | Stride | Far ↓ | Near ↓ | Intact transfer | Intact error ↓ | Background error ↓ | Tile shift ↓ | Ordinary Δ dB | Shadow Δ dB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 / 128 control | disjoint | 2.200 | 9.582 | 0.502 | 55.608 | 43.658 | 2.269 | — | — |
| 64 / 128 | disjoint | 1.519 | 9.226 | 0.519 | 55.503 | 43.964 | 4.393 | −0.0113 | −0.0195 |
| 128 / 64 | disjoint | 1.754 | 9.505 | 0.505 | 55.661 | 43.764 | 3.833 | −0.0083 | −0.0098 |
| 64 / 64 | disjoint | 0.985 | 9.159 | 0.522 | 55.548 | 44.054 | 4.395 | −0.0094 | −0.0182 |
| 128 / 128 | 32 | 1.474 | 9.654 | 0.515 | 55.538 | 43.841 | 0.395 | −0.0016 | −0.0052 |
| **96 / 96** | **32** | **0.943** | **9.296** | **0.522** | **55.530** | **43.985** | **0.380** | **−0.0070** | **−0.0147** |
| 64 / 64 | 32 | 0.656 | 8.919 | 0.532 | 55.544 | 44.289 | 0.193 | −0.0315 | −0.0394 |

- **Wire test.** In 96 [paired observations](../../../scripts/audit_spectral_leakage.py) a continuing strand crosses one that stops. The stopped strand is removed in the control. Raw readings match exactly from 6 px past the boundary. Far and near are the mean per-pair green RMS change at 48–96 and 6–12 px beyond it, in DN16. They measure dependence on the change, which can include brightness or denoising differences. Isolating the high frequencies still gives a far reduction from 1.799 to 0.732 at 96 / 32. The intact transfer is a signed regression coefficient. The two errors measure green RMS against truth in the intact region and on the control background, which still contains the crossing strand.
- **Position test.** For 12 new scenes, compare the same central 160 × 160 sensor region of two 384 px crops separated by 32 px in both axes. Report the average RGB RMS difference in DN16. The closest compared pixels are 96 px from an edge. This tests interior stability to one specific offset. The full export also needs seam, border and other offset tests.
- **Photo test.** Same 16 development sources, one Bayer pattern per source, seven noise conditions, 112 matched observation hashes. Ordinary is the five-condition mean excluding highlights and ADC-only. Control scored 37.5583 dB ordinary and 40.1846 dB in shadows. The 96 / 32 change at ISO 12800 was −0.0128 dB.

The 96 / 32 variant reduced far response on all 96 pairs. Its paired 95% interval for the change was [−1.464, −1.071] DN16. Near response fell only 3%, still above [Quality’s 8.382](../../../diary/2026-12-27-11-04-23-nafnet-pooling-probe.md). Intact error changed by −0.078 DN16 while background error **rose** by 0.327 [0.257, 0.397]. The ordinary PSNR interval was [−0.0142, +0.0001] dB, shadows [−0.0230, −0.0087]. These are descriptive paired bootstrap intervals across seeds or sources, with 10,000 resamples. The variants share one checkpoint and these examples informed the choice.

The 64 / 128 row isolates the geometry of the queued Multiscale experiment. That run also trains with FiLM. Keeping deep windows wide did not rescue the shadow loss here. The 128 / 32 row holds the window size fixed, showing that finer sampling alone with the new boundary handling can reduce distant response by a third.

### Why sample every 32 pixels?

The [fast export](../native-nafnet-envelope-012000/local32-cab.json) advances by 384 − 32 = 352 px. Regular tile origins move by 96 modulo 128 or 32 modulo 64. With stride 32 they advance exactly 11 cells. This keeps the averaging grid aligned on regular tiles. The effective support near a tile boundary still changes. Check terminal tile placement and padding explicitly.

For width 96, first average disjoint 32 px cells and then take a 3 × 3 mean of cell averages, excluding missing cells. For complete cells this is algebraically the same mean. A [CPU FP64 check](check_factorization.py) on all five levels for 256, 320 and 384 px inputs gave [maximum absolute error below 3.1 × 10⁻¹⁶](factorization.json). Test FP16 and TensorRT separately. The denser grid of channel projections, interpolation and extra memory traffic could outweigh the savings.

## A different way to reconstruct fine detail

**Let nearby photosites decide what structure exists. Let a wider field estimate how much to trust it.** Simply shrinking every receptive field discards evidence for denoising. Giving every feature access to distant texture makes it possible to continue a plausible line across a real gap.

In the [current block](../../../src/demosaic/backbones/native_nafnet.py), a local feature `p` is multiplied by an interpolated channel weight computed from averages of `p`. A changed wire can therefore change the gain applied to unrelated features in the same pooling region. Do this in 26 blocks, with additional paths through downsampling and upsampling, and even a finite pooling window gives no hard locality guarantee. The ablations identify one contribution to this effect. Other paths remain.

### A local decoder with a separate noise estimate

1. **Keep the sensor input.** Preserve [signed variance stabilization, Malvar interpolation, both sampled and registered Bayer values, masks, clipping flags and camera metadata](../../../src/demosaic/unified_backbone.py). Retain the calibrated negative-read correction. Pass the original linear readings alongside the learned features for scoring detail. The [earlier packed detector update](../../comparisons/unified-frame/carrier-and-proximal.md) still left severe flat noise and color specks.
2. **Limit what wide context can supply.** A cheap network at lower resolution estimates local noise corrections, uncertainty in blur and a small number of nonnegative regularization strengths. Interpolate these on a sensor-aligned grid. Keep additive features, orientation, phase, color and signed residuals out of this connection. Use bounded changes to a locally computed strength so moving a distant pattern can only alter attenuation within a known range. Test with the wide estimate frozen, shuffled and replaced by the calibrated noise prior.
3. **Fit detail on the native grid.** In a short, fixed support such as 15 × 15, estimate a local background and test oriented zero-mean filters in even and odd pairs. They respond to lines and edges at different subpixel positions. Begin with four directions, allow two to coexist at a crossing, and include a choice of no detail. Compare a continuing line with one that ends locally. A large gradient alone cannot make this decision. In a strict version every input to the signed detail estimate comes from that neighborhood, including the background estimate. A head reading the old deep decoder would violate this constraint.
4. **Test what the detector could have seen.** For each candidate, forward-project a unit detail pattern into the original sensor coordinates. Include the lens displacement, optical blur, pixel integration and the actual Bayer mask. Use a consistent point-spread model to avoid counting pixel integration twice. Work in linear camera units for this step. Do not warp the corrected output a second time.

For a single pattern, let `y` be the raw readings, `m` the projected local background and `t` the projected pattern after removing the fitted background components. One inexpensive approximation to the local fit is

```text
wᵢ = validᵢ / (shot × max(mᵢ, 0) + read_variance + ε)
a  = Σ wᵢ tᵢ (yᵢ − mᵢ) / (Σ wᵢ tᵢ² + λ)
```

Mask saturated and invalid readings. Treat outliers with the read model. With local weights fixed, a distant increase in λ can only shrink this coefficient. Even with several competing patterns, a common bounded gain on the final local vector preserves its direction. Independently modulating each candidate can move the apparent phase. Compare the common gain first. A 2 × 2 fit can handle two correlated components, with a fallback to the local base if they become indistinguishable. Replace the fitted band once to avoid double sharpening. Use the explicit fit as a reference, then benchmark fixed convolutions and a pointwise mixer that approximate it without materializing patch tensors.

For a diagnostic on held-out simulations, estimate geometry using one green phase and score the implied change on the other. Reverse the roles. Keep the held-out samples out of the estimator, including its stem and noise inputs. Reserve tests on red and blue positions before giving them independent amplitudes. Green can establish a location without identifying its color. A missing phase or very low SNR can make several patterns equally plausible. Suppress the extra detail in those cases and measure missed real strands alongside false ones. A [previous green-conditioned gain table](../../comparisons/unified-frame/local-green-conditioning.md) cost 0.073 dB. This test asks whether the actual detector readings support a specific phase and color.

The bound applies to the added detail only. A wide RGB base can still leak, arbitrary local noise can resemble a wire, and different color images can yield the same mosaic. Measure the base independently. For a stronger restriction, limit the base to a local reconstruction plus a smoothly interpolated low-frequency correction, then measure low-frequency changes as well.

### Separate CA, sharpness and ringing

Keep lateral CA as a smoothly varying geometric displacement supported by multiple edges, with lower confidence on clipped, colored or one-sided evidence. Test with sharpening disabled. A change in the color midpoint and a change in edge width answer different questions.

For isolated steps, predict a subpixel center, two side levels per channel and a short nonnegative, normalized line-spread function. Its cumulative sum yields a monotone edge. A narrower profile can sharpen the step without adding an overshoot beyond the estimated levels. Use shared geometry after CA alignment only where the colors support it. Thin strokes, crossings, corners and real nonmonotone texture need the local detail estimator. A spatial mixture or erroneous side levels can still ring. Inspect both the transition and the routing boundary.

On the [worst calibrated plaque profile](../nafnet-pilots/report.md), Envelope already overshot by 2.84% at the base, then 5.49% after the optical head and 6.81% after the directional head. The joint bound left that peak unchanged. Compare the monotone model to the queued Profiles loss at matched edge width, including the base. Measure genuine two-edge strokes for collapse.

## What I would borrow from recent work

- [Zheng et al., Structural Guidance for Unified Joint Demosaicing and Denoising](https://arxiv.org/abs/2608.09995) combine a CFA-aware SwinIR path, adapted structural encoder and clean mosaic prediction. Start with a training-only clean sensor head. On simulated data predict the noise-free mosaic **after** optics and CFA sampling, before read noise or correction. Separately test a masked version against genuinely withheld photosites. Do not train the same prediction to reproduce noisy readings.
- [Sánchez-Beeckman and Buades, Learned Nonlocal Feature Matching and Filtering for RAW Image Denoising](https://arxiv.org/abs/2604.17453) learn matching, filtering and aggregation in RAW space. If shadows remain weak, try one coarse matching block with a small fixed set of offsets and a self-only fallback. Use matches to estimate noise or uncertainty. Sending matched texture straight to the output risks filling gaps with nearby wires.
- [GALOSH](https://arxiv.org/abs/2607.03768) separates local luminance shrinkage from guided chroma estimation in variance-stabilized coordinates. Use a local transform plus separate color fit as a cheap control. Compare noise on flats, periodic false color and genuinely chromatic edges. The sensor stem already handles variance stabilization.

None of these papers establishes performance on this project’s RAW distribution, optical corrections or GB10 export. A larger transformer would need to earn its cost. In the earlier [X-Restormer screen](../v11-backbone-gate0/xrestormer-engine.json) the three warmed engine medians were 188–196 ms at 384 px. [Envelope](../native-nafnet-envelope-012000/local32-engine.json) measured 25–28 ms. The trials were separate. The faster hybrid [NAF-X also lagged early in training](../../comparisons/unified-frame/native-bakeoff-triage.md), with different weight transfer. Neither result rules out a single attention block at low resolution.

## How to test it within 30 seconds

1. **Keep the existing experiments.** Compare the best 26-block pilot with its 96 / 32 version at identical weights first. Recheck the low-light and tile tradeoff on fresh cases. Then fine-tune both from the same parent, with the same draws, duration, optimizer, optical settings and teacher. Keep 128 / 32 as the fallback if shadows regress. Add the auxiliary sensor objective separately.
2. **Screen the local fit before training a new trunk.** On held-out simulations compare true geometry and optics, then estimated geometry and optics. Include a null detail choice, independently colored strands, subpixel shifts, interruptions and hard negatives. If even known geometry cannot lower false continuation at the same intact recall, change the basis or support first. A large gap only with estimated geometry points to a detection problem.
3. **Budget a smaller backbone against a plain control.** Keep 64/128/256 channels and 4/4/6 total encoder plus decoder blocks at the three finest scales. Try six 384-channel blocks at eighth resolution and remove the sixteenth-resolution level. Compare a conventional decoder with the restricted local decoder using the same stem, channels, examples and total latency budget. On the [427-source ordinary subset](../native-nafnet-envelope-012000/report.md#matched-numerical-panels), Directional reached 37.533 dB, Envelope 37.407 and Quality 37.445. Recovering the 0.126 dB gap to Directional while cutting latency is the key risk.
4. **Benchmark before extending training.** The [cached 102 MP exports](../native-nafnet-envelope-012000/report.md#102-mp-export) took 30.29 and 30.34 s on the two scenes. Aim for 23–24 ms per 384 px static engine call as an initial screen. Then measure complete exports, including RAW decoding, selected CA policy, reconstruction, blending and RGB16 output. Check the *timed* precision and grid against the matched parent. Repeat on both scenes.

For the comparison in step 3, convolution MACs per input pixel in a block of width C at level l are approximately `(6 C² + 18 C) / 4ˡ + C² / stride²`, where stride is in sensor pixels. Count down and up projections together as `8 C D / 4^(l+1)` between adjacent widths C and D. The current 64/128/256/512/1024, 4/4/6/6/6 trunk at stride 128 costs 714,957 MACs per input pixel. At stride 32 it costs 722,592. The four-scale control at stride 32 costs 482,680, leaving roughly a third of the original convolution budget for the new design. This arithmetic excludes the stem, heads, pooling, normalization, transfers and activation traffic. Only timing can establish latency.

For any trained endpoint, compare the [full photo and camera panels](../../performance-history.md), ordinary conditions separately, high-ISO repeats, flats, false color and dark-speck controls. Review [fixed native crops](../../fixed-qualitative.md), both fence scenes, the calibrated plaque and IFC at all three noise settings. Check shifted tiles, partial border tiles and overlap strips separately. Reject an apparent gain in wire contrast if gaps close, background texture increases or color alignment worsens.

## Reproduction

The [original two controls](../nafnet-pilots/pooling-probe.json) bind the source hashes and EMA `7d1150e17191384144655b2efcc99e604964da9b466ad698e98ee64437e7cd5a`. [Probe](probe.py) varies the two scale groups. [Overlap](overlap.py) covers 64 and 96 px windows. [Matched width](matched.py) adds 128 px. [Shift](shift.py) and the [supplementary 128 px control](matched_shift.py) compare offsets on seeds 770220–770231. The wire panel uses seeds 452190–452285. The [summary script](summarize.py) checks the receipts, joins paired cases and rebuilds the table from this directory without reading a checkpoint.

```bash
source scripts/env.sh
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
d=docs/results/nafnet-context
.venv/bin/python "$d/summarize.py"
.venv/bin/python "$d/check_factorization.py"
```

To replay inference with the original local checkpoint and development observations, use a new directory for outputs.

```bash
out=$(mktemp -d .cache/context-replay.XXXXXXXX)
for panel in photos wires
do
    for arm in fine deep
    do
        .venv/bin/python "$d/probe.py" "$arm" "$panel" "$out/$arm-$panel.json"
    done
    for width in 64 96
    do
        .venv/bin/python "$d/overlap.py" "$width" "$panel" "$out/$width-$panel.json"
    done
    .venv/bin/python "$d/matched.py" 128 "$panel" "$out/128-$panel.json"
done
.venv/bin/python "$d/shift.py" "$out/shift.json"
.venv/bin/python "$d/matched_shift.py" "$out/shift128.json"
```

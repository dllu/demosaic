# NAFNet detail, optics and speed experiments

The [Stage 2 EMA](results/native-nafnet-corpus-v2-optics-024000/report.md) is the parent. The [Stage 1B review](results/native-nafnet-warm-corpus-v2-240000/report.md) separates training on the new corpus from fitting the optical head. The [six-model gallery](comparisons/unified-stage2/README.md) compares Stage 2 with the five packaged inference modes. The 100- and 24,000-update checks below are intermediate results.

<a id="december-26-selective-results"></a>

<a id="december-27-selective-results"></a>

<a id="december-28-selective-results"></a>

<a id="december-29-selective-results"></a>

<a id="december-30-selective-results"></a>

## January 1 refinement results

[Anchor28 12k](results/native-nafnet-anchor28-012000/report.md) improves 374 of 427 seven-condition photo means against General28 at 12k and qualifies for the combination trial. It stays below 30 s on both exports. High-noise repeat SNR is essentially unchanged. [Cab](results/native-nafnet-anchor28-012000/cab-comparison.png) · [Platform](results/native-nafnet-anchor28-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-anchor28-012000/exact-comparison.png)

[Noise28 12k](results/native-nafnet-noise28-012000/report.md) leaves the repeat-noise gap to Quality at 1.29 dB. Flat28 now qualifies. [Cab](results/native-nafnet-noise28-012000/cab-comparison.png) · [Platform](results/native-nafnet-noise28-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-noise28-012000/exact-comparison.png)

[Pairs28 12k](results/native-nafnet-pairs28-012000/report.md) shows less distant response to a wire edit but weaker contrast on all eight mesh readings against General28. The 128/32 pool helps the left and hurts the right. Both timed exports miss 30 s. [Cab](results/native-nafnet-pairs28-012000/cab-comparison.png) · [Platform](results/native-nafnet-pairs28-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-pairs28-012000/exact-comparison.png) · [Remaining reconstruction gaps](results/nafnet-refinement/report.md#remaining-reconstruction-gaps)

## December 31 selective results

[General4 12k](results/native-nafnet-general4-012000/report.md) finished at 37.044 dB. [General28 and Gentle28 at 6k and 9k](results/nafnet-refinement/report.md#compare-saved-weights) beat their 12k camera scores. Both peak at 6k on the combined photo mean. General28 at 9k has the strongest nominal left mesh among the six snapshots. [Cab](results/nafnet-refinement/cab-comparison.png) · [Platform](results/nafnet-refinement/platform-comparison.png) · [Exact targets](results/nafnet-refinement/exact-comparison.png)

The [GB10 benchmarks](results/nafnet-refinement/report.md#deployment-tests-first) put full-depth Directional at 29.43 and 29.35 s with native FP8 at 384/32. The 37-case replay looks close to FP16, but the synthetic stress errors exceed the normal threshold. FP8 has no measured full-panel score. Encoder30 qualified at all three layouts.

[Gentle28 12k](results/native-nafnet-gentle28-012000/report.md) gains 0.015 dB on 427 photos over General28 and finishes both CLI exports in 29.4 s. Both camera means improve. Shadow PSNR barely moves, nominal left mesh weakens and the calibrated star peak rises to 7.20%. [Cab](results/native-nafnet-gentle28-012000/cab-comparison.png) · [Platform](results/native-nafnet-gentle28-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-gentle28-012000/exact-comparison.png)

[General28 12k](results/native-nafnet-general28-012000/report.md) finished all three panels and the 37-case review. It improved ordinary PSNR on 415 of 427 photos against Generalbase. The 384/32 exports exceeded 31 s and station-fit mesh contrast fell in both directions on both crops. [Cab](results/native-nafnet-general28-012000/cab-comparison.png) · [Platform](results/native-nafnet-general28-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-general28-012000/exact-comparison.png)

[Generalbase 12k](results/native-nafnet-generalbase-012000/report.md) and [Innovation 12k](results/native-nafnet-innovation-012000/report.md) finished training, all panels and 37 native cases each. Both halved distant leakage relative to Multiscale. Generalbase met the 30 s target on both RAWs. Innovation gained 0.001 dB over Generalbase on full427 and missed the speed target. [Cab](results/native-nafnet-innovation-012000/cab-comparison.png) · [Platform](results/native-nafnet-innovation-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-innovation-012000/exact-comparison.png)

[Balance 12k](results/native-nafnet-balance-012000/report.md) and [FiLM 12k](results/native-nafnet-film-012000/report.md) finished training, evaluation and native review. Ordinary photo PSNR trails Quality by 0.130 dB. FiLM recovers 0.025 and 0.037 dB on the two camera panels against Balance.

[Multiscale 12k](results/native-nafnet-multiscale-012000/report.md) completed all panels and native review. A small unseen-camera lead at 6k ([Multiscale](results/nafnet-innovation/nafnet-multiscale-006000.json.gz) versus [FiLM](results/nafnet-innovation/nafnet-film-006000.json.gz)) reversed on the full panel. The final model reduces distant response but loses left cab detail. [Encoder depth](results/nafnet-depth/report.md) tests which removed blocks matter most at initialization.

[Fade 12k](results/native-nafnet-fade-012000/report.md) completed all three panels and the fixed native review. Against Envelope, photo PSNR falls 0.0335 dB while known and unseen camera scores gain 0.0374 and 0.0297 dB. The calibrated stars narrow to 2.45 px, with a worst peak of 7.26%. [Cab](results/native-nafnet-fade-012000/cab-comparison.png) · [Platform](results/native-nafnet-fade-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-fade-012000/exact-comparison.png)

[Envelope 12k](results/native-nafnet-envelope-012000/report.md) finished training on December 26. All panels and 37 native cases are complete. Bounding both optical heads together left [ordinary photos](results/native-nafnet-envelope-012000/ordinary.json) within 0.002 dB of Locality. At similar star sharpness the [center-row peak](results/native-nafnet-envelope-012000/report.md#union-pacific-plaque) fell to 1.76%, while the worst of five rows rose to 6.81%. The [fastest 102 MP exports](results/native-nafnet-envelope-012000/report.md#102-mp-export) averaged 30.29 and 30.34 s. [Cab](results/native-nafnet-envelope-012000/cab-comparison.png) · [Platform](results/native-nafnet-envelope-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-envelope-012000/exact-comparison.png)

[Locality 12k](results/native-nafnet-locality-012000/report.md) completed training, all three panels and native review. [False response on distant crossings](results/native-nafnet-locality-012000/report.md#wire-leakage) falls 1.8% versus Bands with a 0.7% loss of intact wire signal. Photo PSNR is 37.399 dB. The paired change against Bands is −0.0003 dB across seven conditions. The known and unseen camera panels gain 0.0094 and 0.0085 dB. [Paired measurements](results/native-nafnet-locality-012000/ordinary.json) · [Cab](results/native-nafnet-locality-012000/cab-comparison.png) · [Platform](results/native-nafnet-locality-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-locality-012000/exact-comparison.png)

[Compact](results/native-nafnet-compact-012000/report.md) and [Bands](results/native-nafnet-bands-012000/report.md) finished all three panels, both 102 MP exports and native inspection of 37 registered cases each. Both 26-block models gain about 0.15 dB over Quality across seven conditions. On [ordinary noise](results/native-nafnet-compact-012000/ordinary.json) both score 37.408 dB, below Quality at 37.445 and Directional at 37.533. Bands leaves the 0.218 dB shadow deficit unchanged. Both recover about 0.39 dB on known cameras and 0.16 dB on unseen cameras over Directional.

The [cab mesh](results/native-nafnet-compact-012000/cab-comparison.png) is much clearer than with the 18-block student, especially on the right. Weak left crossings, bright points and [star ringing](results/native-nafnet-compact-012000/calibrated-star-row.png) persist. The fastest 102 MP means were 32.7 s for Compact and 31.7–31.9 s for Bands with 32 px overlap. These export settings still need quality validation. Keep Quality 2 for everyday use. [Platform](results/native-nafnet-compact-012000/platform-comparison.png) · [Exact targets](results/native-nafnet-compact-012000/exact-comparison.png) · [PSNR history](performance-history.md)

The following development scores use the same 80 ordinary observations on 16 photographs. This subset helped select the design. [Quality averaged 37.604 and Directional 37.688](results/nafnet-student-preview/student72-matched-summary.json).

| Model | 100 steps | 3k | 6k | 12k |
| --- | ---: | ---: | ---: | ---: |
| Compact | [37.367](results/nafnet-student-preview/compact-000100.json) | [37.530](results/nafnet-student-preview/compact-003000.json) | [37.547](results/nafnet-student-preview/compact-006000.json) | [37.561](results/native-nafnet-compact-012000/ordinary.json) |
| Bands | [37.367](results/nafnet-student-preview/bands-000100.json) | [37.530](results/nafnet-student-preview/bands-003000.json) | [37.547](results/nafnet-student-preview/bands-006000.json) | [37.561](results/native-nafnet-bands-012000/ordinary.json) |
| Locality | [37.366](results/nafnet-student-preview/locality-000100.json) | [37.529](results/nafnet-student-preview/locality-003000.json) | [37.546](results/nafnet-student-preview/locality-006000.json) | [37.560](results/native-nafnet-locality-012000/ordinary.json) |
| Envelope | [37.369](results/nafnet-student-preview/envelope-000100.json) | [37.528](results/nafnet-student-preview/envelope-003000.json) | [37.545](results/nafnet-student-preview/envelope-006000.json) | [37.558](results/native-nafnet-envelope-012000/ordinary.json) |

## December 22 results

[Detail 72k](results/native-nafnet-detail-072000/report.md) and [Directional 24k](results/native-nafnet-directional-024000/report.md) completed training, the three full panels and visual review of all 37 registered cases. [PSNR history](performance-history.md) · [Cab mesh at native resolution](results/native-nafnet-directional-024000/cab-comparison.png) · [Matched star profiles](results/native-nafnet-directional-024000/report.md#union-pacific-plaque)

- Detail improves both mesh directions across all four cab cases. Many left crossings are still absent, and the interrupted-wire test shows more influence beyond the edited strand. The original Stage 2 and Detail score 37.54250 and 37.54483 dB on all 427 photos. The five ordinary conditions gain 0.009 dB. Measured camera PSNR falls 0.060 dB on known and 0.192 dB on unseen scenes.
- Directional keeps the same scores at zero lens prior. With the same calibrated field, star width drops from 2.86 to 2.68 px. Worst adjacent-row overshoot remains 5.44%. Both models have zero flagged dark cab spots, as does [Quality 2](results/quality2-preview/report.md). Keep Quality 2 as the local recommendation.

## December 25 student result

The [18-block student at 84k](results/native-nafnet-detail-student-084000/report.md) finished training in 47.75 active hours. Its three full panels and 37-case review are complete. The 384 px TensorRT layout with 64 px overlap averaged **29.44 s on the cab and 29.35 s on the platform**. The separate FP32 photo panel fell to 36.535 dB, down 1.010 dB from Directional. The [cab comparison](results/native-nafnet-detail-student-084000/cab-comparison.png) shows weaker crossings with both noise profiles. Keep Quality 2 for restoration.

The [finished student](results/native-nafnet-detail-student-084000/review.json) scored 36.90 dB on the 16-photo preview above.

## December 24 student check

The [72k EMA](results/nafnet-student-preview/nafnet-detail-student-072000.json) is an intermediate result. On the [same 16 development photos](results/nafnet-student-preview/student72-matched-summary.json), the five ordinary-noise conditions averaged [36.45 dB at 42k](results/nafnet-student-preview/nafnet-detail-student-042000.json), [36.68 at 60k](results/nafnet-student-preview/student-060000.json) and [36.86 at 72k](results/nafnet-student-preview/student-072000.json). Quality scored 37.60 and Directional scored 37.69. The student trailed Quality on all 80 observations. The measured-camera subset also trails Quality by 0.073 dB on known and 0.217 dB on unseen scenes. See the [completed 84k review](#december-25-student-result) for the final measurements.

On [96 crossing tests with the 72k EMA](results/nafnet-student-preview/student72-crossing-cpu.json), the 48–96 px response fell to 1.61 DN16 RMS from [Directional’s 3.35](results/native-nafnet-directional-024000/crossing-leakage.json). Quality reached 1.34. Transfer on intact wires fell to 0.452 versus 0.545 for Directional and 0.478 for Quality. The student used CPU FP32 with the same seeds and scoring as the CUDA FP32 controls.

The [102 MP cab export](results/nafnet-student-preview/student72-local32-cab.json) took 26.29 and 24.84 seconds including I/O, or 26.89 and 25.40 seconds by process wall clock. Both RGB16 hashes match. The [experimental TensorRT policy](results/nafnet-student-preview/student72-local32-engine.json) used 850 tiles of 384 pixels with 32 pixels of overlap. The speed result is specific to this scene and layout. The PSNR checks above use separate FP32 inference. Image quality at this overlap still needs review.

## Goals and controls

| Measurement | Original Stage 2 result | Experiment target |
| --- | --- | --- |
| Five ordinary noise conditions, 427 photographs | +0.079 dB vs Quality | +0.20 dB |
| Known / unseen measured CFA | −0.552 / −0.147 dB vs Quality | Close both gaps, also check high ISO and shadow variance |
| DSCF3689 calibrated star width, RGB midpoint spread | 2.84 px, 0.083 px | At most 3 px, maintain alignment |
| Bright overshoot on the star row and four neighboring rows | 2.19% central, 5.77% worst | Below 1% |
| DSCF3842 cab contrast relative to DSCF3835 | 17.9–31.4% | At least 40% in each direction, region and noise profile |
| Dark specks across the two original cab regions | 1 nominal, 4 station fit | Zero in both profiles |
| Distant false wire change at a crossing | 2.75 DN16 RMS vs Quality 1.34 | Match Quality while retaining the intact crossing |
| Native 102 MP RGB16 export including I/O | 66–67 s with bounded TensorRT | 25–30 s on GB10 |

These are design targets. A steeper edge alone can come from ringing, and wire contrast can increase when a model extends a strand across a gap. Check both signs of the response, both cab directions, color, flat fields, isolated lamps, tile shifts and the matched-parent boards. The real JPEGs and ISO 100 images provide visual comparisons only. All protected captures and siblings stay outside training.

## Local run

| Stage | Updates | Effective batch | Main change |
| --- | ---: | ---: | --- |
| Detail | 72,000 | 32 | Fit the trunk with the Stage 2 optical head frozen. Marginalize extreme sub-black detector readings before the green skip and learned path, preserving the original clipping decision. |
| Directional | 24,000 | 16 | Freeze the trunk. Fit both local heads on identical soft/sharp detector codes. Add directional differences and green-supported, clipping-aware color guidance. |
| Student | 84,000 | 24 | Keep half of the residual blocks at every scale based on relative activation changes over 16 training microbatches. Distill from the frozen directional EMA on identical measurements with direct target supervision. |

The [schedule](../configs/nafnet-detail.json) uses fresh AdamW and EMA for each stage. The frozen photo split contains 117,213 photographs. The camera-linear slot uses all 277 approved binned caches from the reviewed RAW release. The prior 106-image index is verified as a parent dependency. Paired data, PixelShift and exact flats keep their own slots. On photo steps, 22% probability selects four independent exposures of a shared latent image at elevated noise, 18% selects strand interventions, and 60% selects ordinary photos. Mean error and flat-area noise variance receive separate penalties. Strand pairs change a gap, location or color while sharing photons and read noise outside the finite change. The loss measures signed response and penalizes changes outside a two-pixel guard.

Optical training mixes Gaussian, circular-pupil and field-dependent blur, with perturbed radial and decentered color offsets. The detector loss projects prediction error at the true color sites using a native Gaussian approximation. It cancels static simulator discrepancies and masks saturated observations. The optical head also penalizes excess excursion beyond the local target range. The student takes an optical batch every fourth update. Its teacher adds no deployment work.

For supported camera RAWs, `--mode unified --ca-prior decentered` tests two-dimensional shifts against the standard radial estimate. Each color needs 24 or more observations and a reduction greater than 10% in median spatial validation error. The embedded or blind fallback remains available. The fixed comparisons retain `auto` for comparability.

## Selective students

Compact, Bands, Locality and Envelope have finished training and evaluation. Fade is the first of [three follow-up pilots](results/nafnet-pilots/report.md). They all start from the same [Directional 24k EMA](results/native-nafnet-directional-024000/report.md). The 84k weights play no role in their initialization. Each keeps all three early encoders and every decoder, removing four residual blocks from the last encoder and six from the bottleneck. This preserves 26 of 36 blocks.

In a [CPU FP32 initialization check](results/nafnet-student-preview/selective-init.jsonl), bypassing those ten blocks gave 37.251 dB versus 37.688 dB for the intact teacher on the same 80 ordinary-noise observations of 16 development photos. The record's `ids` selects the groups where `keep` applies. We used this subset to choose the design. See the [completed comparisons](#december-27-selective-results) for Compact, Bands, Locality and Envelope.

| Run | Change from the preceding recipe | Main check |
| --- | --- | --- |
| `compact` | Selective pruning with teacher guidance at the last encoder, bottleneck and output, plus direct supervision | Ordinary photo and camera PSNR, plaque and mesh detail |
| `bands` | Add independent black-level offsets per Bayer phase, row and column before quantizing simulated repeat exposures | Shadow color, residual banding, sky texture and isolated specks |
| `locality` | Also score the response to a changed strand separately at distances (6, 12], (12, 24], (24, 48] and (48, 96] pixels | Distant leakage, correct crossings and response inside the changed area |
| `envelope` | Also limit both optical heads together to the pre-sharpening 5×5 range plus 0.5% of its span in signed GAT space | Star overshoot, transition width and color alignment |

Each independent run uses the [same seed and schedule](../configs/nafnet-detail.json), 12,000 updates of 24 examples, and the same frozen teacher. The last 2,000 updates use 320-pixel patches. Preview checkpoints are at 100, 3,000 and 6,000 updates. Evaluate each endpoint against Directional and compare adjacent experiments to isolate each change.

For each endpoint, time both cached 102 MP GFX100S RAWs through RGB16 export. The extra 384-pixel TensorRT trial uses 32 pixels of overlap, reducing the grid from 1,036 to 850 tiles. It has a separate engine receipt and runs alongside the 64-pixel control and both 1,024-pixel policies. Check the shifted-grid and distant-lamp responses alongside elapsed time. [Locality’s completed exports](results/native-nafnet-locality-012000/report.md#102-mp-export) missed 30 s under variable GPU load. Envelope also missed 30 s, by 0.03 s in its fastest individual trial.

## Reconstruction queue

The [priority queue](../scripts/run_nafnet_reconstruction.py) checks the Fade, Balance and FiLM endpoints and numerical reviews under the GPU lock. Every post-FiLM model starts independently from the same Directional 24k EMA. They inherit FiLM, structured noise and teacher fade through 8k. Of the original three [recipes](../configs/nafnet-detail.json) below, Multiscale is complete. Profiles and Sustain are deferred.

| Experiment | Budget | Comparison |
| --- | ---: | --- |
| Multiscale | 12k | Compare with FiLM. Use 64 px channel pooling at the three highest resolutions, mirrored in the decoder. Retain 128 px in the deepest encoder, bottleneck and corresponding decoder. |
| Profiles | 12k | Compare with Multiscale. Add linear RGB profile losses before and after sharpening and change one in eight optical batches to synthetic slants, tapered tips and thin strokes. |
| Sustain | 48k | Combine Profiles with a longer schedule, more ordinary photos and a training-only screen for block selection. Evaluate this as a combined recipe. |

The [pooling probe](../diary/2026-12-27-11-04-23-nafnet-pooling-probe.md) used short windows everywhere. Check both the 48–96 px response on unchanged areas and transfer on intact wires. Also check whether the deeper 128 px windows protect shadow PSNR. In [Profiles](../scripts/nafnet_directional_training.py) the base sees the blurred target and the sharpened output sees the sharp target on matched sensor observations. Each loss measures excursions past the target range along rows and columns. Review all five star rows, transition widths and RGB alignment. The registered photos stay evaluation-only.

Sustain keeps 26 blocks. The [block screen](../scripts/nafnet_block_screen.py) bypasses each of the 20 blocks in the last encoder and bottleneck in turn. It ranks lost sRGB PSNR per measured millisecond within each group on 32 training crops. It keeps the proposed indices only if the joint selection beats the original on another 32 training crops. These eager block timings only guide initialization. The stored recipe fixes the choice through optimizer resumes. Full 102 MP TensorRT exports still measure deployment speed.

Sustain uses 15,836 ordinary photo updates, 5,840 repeats and 4,724 strand updates. The first 12k recover the same 3,944 ordinary photo slots as Envelope. Learning rate decay starts at 32k and the final 8k use 320 px patches. All three runs use 24 examples per update. Their 72,000 updates total 1,728,000 examples.

## Sensor architecture trials

The [seven original experiments](results/sensor-trials/report.md) are deferred. Their recipes cover overlapping channel means, Bayer supervision, edge profiles, local periodic detail, noise modulation and a four-scale trunk. The [preliminary tests](results/sensor-trials/colab-t4.jsonl) measure synthetic forward and backward execution. General4 tested the four-scale design with the same photo sampling as Generalbase. It lost 0.244 dB on ordinary noise.

## Learned reconstruction

[Generalbase and Innovation](results/nafnet-innovation/report.md#completed-pair) restored ordinary photo sampling and broadened strand geometry. Only Innovation adds the 2,016-parameter Bayer residual head. Both lost ground after the halfway preview. The [28-block comparison](results/nafnet-depth/report.md#development-previews) tests whether more encoder depth and a lower peak learning rate can help.

## Operation

The [priority queue](results/nafnet-depth/capacity-handoff.json) completed. The [refinement service](results/nafnet-refinement/expanded-handoff.json) verified the handoff and took the queue lock.

1. FiLM optical replay and Multiscale evaluation are complete.
2. Generalbase and Innovation are complete at 12k, including export timings and native review.
3. [General28 12k](results/native-nafnet-general28-012000/report.md) and [Gentle28 12k](results/native-nafnet-gentle28-012000/report.md) completed training, numerical panels and native review.
4. [General4 12k](results/native-nafnet-general4-012000/report.md) completed training, evaluation, export timings and native review.
5. The [GB10 benchmarks](results/nafnet-refinement/report.md#deployment-tests-first) are complete. Encoder30 passed the export budget on both files.
6. The [earlier EMAs](results/nafnet-refinement/report.md#compare-saved-weights) and [four star gains](results/nafnet-refinement/report.md#inference-diagnostics) are evaluated.
7. Anchor28 and Pairs28 are complete, including the Pairs28 128/32 pooling replay. Noise28 completed training, numerical panels and native review. Its full-frame timings are in progress. Profile28 and Encoder30 follow, 12k each.
8. [Conditional trials](results/nafnet-refinement/report.md#conditional-training) include Flat28 because Noise28 exceeded both flat thresholds. Synthesis runs if multiple changes qualify. The decisions appear under `docs/results/nafnet-refinement/`. A skipped trial has no training result. Synthesis also binds its selection in `.cache/unified-v11/dec26/synthesis-decision.json`.
9. The [recovery queue](results/nafnet-recovery/report.md) follows the refinement service under the same lock. Its [nine frozen trainers](results/nafnet-recovery/initial-handoff.json) use `f2d2d7a8`. The [supervisor](results/nafnet-recovery/handoff.json) uses `3d48a8d1`. It checks both public CLI controls and the 6k, 9k and 12k learning curve of the selected candidate.

The nine deferred jobs keep their frozen sources. Revisit Profiles, Overlap or Mosaic to isolate a specific contribution to the current recipe. The old Mosaic and Four pair would use fewer ordinary photos. Reserve a long run for the best supported model, since Sustain changes block selection, sampling and schedule together. Edges, LocalFit, Precision and Combined can wait for a specific failure of the learned path. The [local fit](results/sensor-trials/report.md#local-fit-at-initialization) lost ordinary PSNR on every development photo at initialization.

The service survives logout with reduced CPU and I/O priority. After reboot, rearm the unfinished refinement queue with `scripts/arm_nafnet_detail.sh --refinement`. Rearm the unfinished successor with `scripts/arm_nafnet_detail.sh --recovery`. It waits for the refinement completion marker and queue lock. Verified checkpoints, decisions, previews and reports are reused. Pausing saves the optimizer after the current update and releases the GPU. An evaluation or export may finish first.

```bash
systemctl --user status demosaic-nafnet-{refinement,recovery}
cat .cache/unified-v11/dec26/{priority,refinement,recovery}-status.json
tail -n 1 .cache/unified-v11/dec26/{priority,refinement,recovery}-queue.log
scripts/arm_nafnet_detail.sh pause
scripts/arm_nafnet_detail.sh resume
```

Frozen trainers live under `.cache/unified-v11/dec26/`. Multiscale, Profiles and Sustain use `aca03295`, the seven original sensor trials use `f0ca5c9a`, Generalbase and Innovation use `1fa2a189` and the three capacity trials use `1b133f3b`. The original four refinement trials use `6e7ebafd` and the three conditional trainers use `5dbfe271`. The shared cache links to the external run directories. Optimizer saves every 500 updates include raw and EMA state. Rebuilding on another host requires the same revisions and data hashes. The export-only ONNX dependencies are isolated in the job cache.

Earlier trainers remain archived here too. Detail used `c32edf36`, Directional and the original student through 72k used `63a32636`, and [student recovery](../diary/2026-12-24-19-12-36-student-optics-recovery.md) and the four follow-ups used `a2727186`. The superseded `3ab3d00d` snapshots remain available. The old `demosaic-dec26` failure at 72,004 predates recovery. The selective runs and three pilots have since finished.

The queue checks a 16-photo development panel at 100 updates, the first scheduled EMA and halfway. The refinement service also checks 9k. Full evaluations include 427 photos, measured cameras, repeat noise, PixelShift, optical response, interrupted wires, flat fields and the fixed scenes. From Generalbase onward the priority service also compares full optical graph replay with the 384/32 baseline on both RAWs. It checks matching input, checkpoint, engine and TIFF hashes. Numerical completion and native review are tracked separately.

## Intermediate check at 24,000 updates

The [24k EMA and Stage 2 controls](results/quality2-preview/report.md) separate training from sensor correction and lens calibration. Training has used 768,000 examples in 54,580 active seconds at this checkpoint. Both the 24k EMA and the unmodified Stage 2 weights with the sensor correction have zero flagged dark specks across both cab regions and both noise profiles. The detail EMA retains stronger wire contrast, with gaps still visible. With the original lens table, both models have about 0.50 px RGB separation on the central star row. Fitting a checked radial field brings both below 0.10 px. Overshoot remains above target.

The [24k review](results/quality2-preview/report.md#training-decision) informed the decision to finish both stages. The endpoint reports use embedded profiles and a separate frozen refined plaque fit. A matched replay of the automatic validated lens policy on the completed models would be needed before replacing Quality 2. The existing validated Detail crops are from 24k.

## First 100 updates

The first [detail EMA](results/native-nafnet-detail-000100/nafnet-detail-000100.json) is an intermediate check on the input correction. It used 3,200 exposures in 300.23 active seconds including compilation. The update-100 snapshot has SHA256 `68104669320cf5890c58b60e8be6c51290dd5b010ce40dfd6f294a70e3031411`. [Training recipe and calibration](results/native-nafnet-detail-000100/recipe.json).

| DSCF3842 profile at +4 EV | Stage 2 left | Detail left | Stage 2 right | Detail right |
| --- | ---: | ---: | ---: | ---: |
| Nominal ISO 6400 | 17.9 / 21.6 | 17.8 / 22.1 | 31.1 / 31.4 | 31.5 / 33.5 |
| Station fit | 19.4 / 22.9 | 20.1 / 23.2 | 29.0 / 30.9 | 29.7 / 33.4 |

[Coherent contrast](results/native-nafnet-detail-000100/cab-contrast.json) is in percent relative to the independent DSCF3835 ISO 100 exposure, two directions per cell. The left region still loses crossings. On the unmodified sensor data the [speck detector](results/native-nafnet-detail-000100/shadow-specks/vs-80k.json) finds zero across both regions and profiles, compared with 1 / 4 for Stage 2 and 25 / 25 at 80k. The third column below uses the original codes. The fourth is a separate edited-input diagnostic. Faint colored points remain. [Input hashes, conditioning and registered native ROIs](results/native-nafnet-detail-000100/cab-receipt.json).

![Noisy cab, Quality, update 100, input control and independent ISO 100 reference](results/native-nafnet-detail-000100/shadow-specks/cab-specks.png)

The ordinary mean on the [16-photo preview](results/native-nafnet-detail-000100/preview.json) is 37.6673 dB against [37.6672 dB for Stage 1B](results/native-nafnet-detail-000100/stage1b-preview.json) on the same observations. This small movement is inconclusive. The pilot changes both input treatment and weights. The [earlier matched intervention](results/nafnet-speck-paths/report.md) isolates the input effect. No pilot result has been entered in the full427 chart.

## Inference speed

On the original Stage 2 weights the [384-pixel single-pass experiment](results/native-nafnet-corpus-v2-optics-024000/report.md#gb10-speed-and-spatial-support) cut mean 102 MP cab export time from 66.5 to 38.3 s. This is a separate TensorRT layout. It limits influence from distant light sources in the tested geometry. Full photo and fixed-crop validation of accelerated layouts remains open.

```bash
source scripts/env.sh
work=.cache/unified-v11/dec26
export PYTHONPATH=src:scripts:$work/onnx-deps:$work/onnx-libs
ck=.cache/unified-v11/nafnet-corpus-v2-optics/nafnet-corpus-v2-optics-024000.safetensors
.venv/bin/python scripts/benchmark_native_engine.py nafnet "$work/local-replay.json" --checkpoint "$ck" --size 384 --single-pass --export-missing
.venv/bin/python scripts/time_native_raw_export.py "$ck" "$work/local-timing-replay.json" --scene cab --local-pass
```

The timing script checks engine dispatch, checkpoint binding, RGB16 dimensions and repeated output hashes. For a custom RAW, pass `--unified-engine-dir .cache/unified-v11/trt/<checkpoint-sha256>/local-pass` to unified inference with the matching checkpoint. Run GPU measurements separately from training.

# Matched trials after General4

December 31, 2026. The [expanded queue](expanded-handoff.json) is waiting for General4 and its evaluations. General4 has passed 10k of 12k updates. The [first handoff](handoff.json) records the original four trials. Their 48,000 updates remain scheduled. Three conditional trials add up to 36,000 more. The maximum after General4 is 2,016,000 examples. **GPU timings, training of the new recipes, numerical evaluation and native inspection are pending.** [Operation and restart](../../nafnet-detail.md#operation)

## Deployment tests first

1. Time General28 at 384/32 and 448/32, then Directional at 384/32 and 416/32. Each number pair specifies tile size and overlap in sensor pixels.
2. Repeat both Directional layouts with [explicit E4M3FN quantization](../../../scripts/native_fp8.py). Compare each against FP16 on the same grid. The [384](fp8-384-scales.json) and [416](fp8-416-scales.json) exports use the same synthetic calibration. They quantize inputs and weights of 88 deep pointwise convolutions, leaving other layers unchanged. The [TensorRT experiment](../../../scripts/benchmark_native_engine.py) records the inspector output, requires evidence of FP8 compute and reports the selected tactics. Count actual compute layers separately from conversions.
3. Test [Encoder30 at initialization](../../../scripts/prepare_encoder30.py) at 384/32, 416/32 and 448/32. Keep all eight final encoder blocks and bottleneck indices 0, 1, 2, 9, 10 and 11. Include 96/32 overlapping channel means, zero-initialized stage modulation and the bounded optical head. Its timing checkpoint is separate from the training directory.

The [CPU preflight](preflight.json) checked all five new graphs. The [FP8 simulation](fp8-cpu.jsonl.gz) used the exported scales with FP32 accumulation. The 16-photo ordinary mean fell 0.00583 dB against the [intact teacher](../nafnet-depth/probe.jsonl.gz). On clipped synthetic noise, adding independent stress draws to calibration reduced the worst observed RMS from 0.0127 to 0.00442. This still exceeds the FP16 limit of 0.001. The research-only CLI option `--benchmark-deep-fp8` permits timing at respective RMS limits 0.001, 0.003 and 0.006 for synthetic input deviations 0.01, 0.25 and 0.6. The normal path rejects these experimental engines. The GPU must still pass the stress checks, time real exports, and reproduce the 37 fixed cases with matched star and mesh measurements.

The [frozen 30-block bypass](encoder30-bypass.jsonl.gz) scored 37.564 dB on those 16 photos, 0.047 above the older split-depth variant and 0.123 below Directional. It gained 0.521 dB on 7D-1 and 0.346 on the bedroom tapestry across [both acquisitions](encoder30-camera.jsonl.gz) compared with [Directional](../native-nafnet-directional-024000/primary-rows.jsonl.gz). That bypass kept the original teacher pooling. The timing probe uses the planned student pooling. Neither is a trained endpoint or a full427 result.

## Compare saved weights

[General28 at 12k](../native-nafnet-general28-012000/report.md) beat Generalbase on 415 of 427 ordinary photo means. Yet on the same 80 development observations, its mean fell from [37.55867 dB at 6k](../nafnet-depth/nafnet-general28-006000.json.gz) to [37.54408 at 9k](general28-009000.json.gz) and [37.53884 at 12k](../native-nafnet-general28-012000/primary-rows.jsonl.gz). Only three of 16 source means improved from 6k to 9k and none from 6k to 12k. The 9k check used CPU IEEE FP32, the others CUDA IEEE FP32. Inputs matched by photograph, noise condition and Bayer tensor digest. The subset helped select the experiments.

At [9k](gentle28-009000.json.gz), Gentle28 reached 37.55165 dB on the same inputs, 0.00758 above General28. At [12k](../native-nafnet-gentle28-012000/primary-rows.jsonl.gz) it reached 37.54764 dB on the same 80 observations with CUDA IEEE FP32. Both schedules had their best preview means at 6k.

On the [matched 12k panels](../native-nafnet-gentle28-012000/paired-general28.json), the lower peak rate improved both photo means, both camera means and ISO 12800. Shadows fell by 0.00085 dB. That change is very small, but it excludes the lower rate under the [existing selection rule](#conditional-training). The four matched trials retain the original peak rate of 0.00006.

The [diagnostics](../../../scripts/run_nafnet_refinement.py) compare the saved General28 and Gentle28 6k and 9k EMAs with their own 12k controls. They use the full 427 photographs, measured camera panels and the same optical, repeat, PixelShift, wire, sky, flat and native evaluations as the control. They record paired differences by source and scene, separating ordinary noise from the full seven conditions. These are intermediate checkpoints. Choosing a checkpoint on these results makes the comparison exploratory.

The [six-read evaluation](../../../scripts/confirm_spectral_snr.py) also records sums in six brightness and texture groups at each noise level on the frozen 512 sources. Divide each error sum by that group’s pixel count. Variance uses the sample correction. The squared bias estimate subtracts variance divided by six from squared mean error and can be negative. The sum of those two components equals mean squared error. The previous 12k panels stay intact, with separate replays bound to the earlier observation hashes.

## Inference diagnostics

- **Stars.** On General28 and Directional, test gains 1, 0.75, 0.5 and 0 on the learned directional second differences. Keep Bayer guidance, bounds, calibrated lens offsets, blur, detector thresholds and 512/128 layout fixed. Compare width, RGB midpoint spread and the largest bright excursion across five registered DSCF3689 rows. Check the unity replay against the original linear output. The default remains 1.
- **Throughput.** Compare 448/32 for General28 and 416/32 for Directional with matched 384/32 controls. These use 588, 713 and 850 tiles respectively on the padded 11,680 × 8,768 frame. Directional’s 384 px stride preserves 128 px pool alignment away from the final boundary. The static export accounts for partial trailing windows. The GPU trial compares FP16 TensorRT against FP32, times graph replay on and off twice per scene, and checks identical RGB16 hashes within each layout. It also captures lamp transfer, origin shifts and fixed native outputs against 384/32. Different layouts can change pixels.
- **Interpretation.** The 30 s target includes CLI startup, RAW decoding and TIFF writing on both cached 102 MP inputs. A faster tile layout still needs visual inspection. Optional inference failures are logged independently so training can continue.

## Training order

Each [recipe](../../../configs/nafnet-detail.json) starts from the Directional 24k EMA with SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`. The first four inherit General28’s retained blocks, seed, 3,944 ordinary photo updates, peak rate 0.00006, 12,000 updates and batch of 24. Only Pairs28 changes the independent background count on strand batches. The [losses](../../../scripts/nafnet_refinement.py) add no inference layers.

| Trial and CPU check | Change from General28 | Main measurements |
| --- | --- | --- |
| [Anchor28](anchor28-cpu.jsonl) | Keep half the original teacher output and feature weights after step 6,000 only on photo batches. Other non-optical batches finish fading by 8k. Optical batches receive no teacher loss. | Late ordinary PSNR, camera scores and high ISO |
| [Pairs28](pairs28-cpu.jsonl) | Use two states of one background with two independent reads each. Couple shot, read and tail draws between matching states. Keep the signed change and leakage losses. Add within-state repeat risk with coefficient 0.12. Vary pitch, blur, curvature, isolated strands, gaps and local photographic texture. | Both wire directions under both profiles, intact and missing segments, distant leakage, fur and rooftop spokes |
| [Noise28](noise28-cpu.jsonl) | Mix the existing four-read loss equally with risk grouped by clean local brightness and texture. Normalize by shot plus read variance with a small floor. Keep mean error, random variation and coarse fluctuations separate in the loss. Limit relative weights to 0.5–2 before support weighting. | High ISO and shadow PSNR, six-read bias and variance, flat color noise, IFC sky and true texture |
| [Profile28](profile28-cpu.jsonl) | Add 0.025 times the worst 5% of nine-sample RGB profiles along target edge normals. Use slope centroid and spread, direct shape and out-of-range excursions. Apply 75% to the final optical result and 25% to the proposal before bounds. | All five plaque rows, alignment, small lettering, slants, tapered tips, highlights and halos |

Brightness breaks are 0.005 and 0.04 in linear camera RGB. A local high-pass energy above 0.04 in units of sensor variance defines texture. The groups use clean targets. The new controls are hypotheses. A real-camera noise fit or a longer combined run would need further evidence.

After Pairs28, replay all fixed cases with 128/32 channel pooling at the original 512/128 tile layout. In the [General28 CPU diagnostic](pooling-cpu.jsonl.gz), wider pooling raised nominal left mesh contrast from 14.64/16.12% to 15.60/17.17% and reduced right contrast from 33.66/31.57% to 32.87/30.48%. The missing left crossings and bright point persisted. Both noise profiles use DSCF3842 at +4 EV. The independent ISO 100 exposure supplies a qualitative reference only.

## Conditional training

Each trial starts independently from Directional and runs 12k updates if selected. Decisions are recorded alongside the experiment.

| Trial and CPU check | When it runs | What changes |
| --- | --- | --- |
| [Encoder30](encoder30-cpu.jsonl) | One tested layout averages at most 30 seconds of CLI wall time on each of the two 102 MP files, two graph exports apiece | Restore both remaining encoder blocks in General28. Retest the trained weights at 384 and all qualifying layouts. |
| [Flat28](flat28-cpu.jsonl) | Noise28 exceeds Quality on mean high-pass green or opponent chroma RMS over 96 paired surfaces | Add 0.03 times a robust log-power cost to Noise28. Subtract the clean constant or slope in linear RGB, then a Gaussian of sigma 4 px. Give equal weight to green and the R−G/B−G pair with a 4 DN16 scale. Retain all 240 exact-flat updates and all photo slots. |
| [Synthesis](synthesis-all-cpu.jsonl) | At least two distinct changes qualify | Combine selected changes and test their interaction. The linked synthetic check exercises every option together. The final choice remains open. |

The [selection code](../../../scripts/nafnet_selection.py) compares completed 12k student evaluations with General28. Depth and teacher anchoring each require gains on ordinary and seven-condition PSNR. The 0.00003 peak also requires no regression on either camera mean, shadows or ISO 12800. The untrained 36-block FP8 experiment stays separate from this student comparison.

Pairs28 needs better contrast on the weaker nominal left direction and across the eight mesh values, without increased distant leakage. Profile28 needs a lower worst star peak, width at most 3 px and no increase in RGB midpoint spread. Noise28 or Flat28 needs better shadow and ISO 12800 PSNR and high-noise repeat SNR without increasing combined green and chroma error. Prefer Flat28 if it improves both flat metrics over Noise28 and passes those checks. The selection receipt binds the input panels and recipe on resume. This is exploratory selection. Inspect native photographs and independent references before drawing a deployment conclusion.

## Verification and review

The four original trainers use revision `6e7ebafd`, the three conditional trainers use `5dbfe271`. CPU synthetic checks used 48 px patches, finite losses and gradients for repeat, fine detail and optics. The 416 and 448 px CPU optical forwards and static ONNX checks used the real EMA weights. GPU gradient checks at 256 and 320 px precede each new run. Previews are scheduled at 100, 3k, 6k and 9k. The optimizer saves every 500 steps.

At 12k the queue runs the normal numerical and native suite, pairs the scores with General28 and times the standard export paths. Training completion, numerical evaluation and actual visual inspection have separate records. The registered captures and siblings remain outside training. No public inference setting changed.

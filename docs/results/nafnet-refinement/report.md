# Matched trials after General4

December 30, 2026. The [handoff record](handoff.json) shows the original priority service holding the queue lock at Gentle28 update 9,653. General4 follows Gentle28. A second service waits for the lock and the priority completion record. It checks each predecessor’s recipe, EMA and numerical review before running the diagnostics and four trials below. The added training budget is 48,000 updates or 1,152,000 examples. **Training and GPU evaluation of these trials are pending.** [Operation and restart](../../nafnet-detail.md#operation)

## Compare existing weights first

[General28 at 12k](../native-nafnet-general28-012000/report.md) beat Generalbase on 415 of 427 ordinary photo means. Yet on the same 80 development observations, its mean fell from [37.55867 dB at 6k](../nafnet-depth/nafnet-general28-006000.json.gz) to [37.54408 at 9k](general28-009000.json.gz) and [37.53884 at 12k](../native-nafnet-general28-012000/primary-rows.jsonl.gz). Only three of 16 source means improved from 6k to 9k and none from 6k to 12k. The 9k check used CPU IEEE FP32, the others CUDA IEEE FP32. Inputs matched by photograph, noise condition and Bayer tensor digest. The subset helped select the experiments.

The [diagnostics](../../../scripts/run_nafnet_refinement.py) compare the saved General28 and Gentle28 6k and 9k EMAs with their own 12k controls. They use the full 427 photographs, measured camera panels and the same optical, repeat, PixelShift, wire, sky, flat and native evaluations as the control. They record paired differences by source and scene, separating ordinary noise from the full seven conditions. These are intermediate checkpoints. Choosing a checkpoint on these results makes the comparison exploratory.

The [six-read evaluation](../../../scripts/confirm_spectral_snr.py) also records sums in six brightness and texture groups at each noise level on the frozen 512 sources. Divide each error sum by that group’s pixel count. Variance uses the sample correction. The squared bias estimate subtracts variance divided by six from squared mean error and can be negative. The sum of those two components equals mean squared error. The previous 12k panels stay intact, with separate replays bound to the earlier observation hashes.

## Inference diagnostics

- **Stars.** On General28 and Directional, test gains 1, 0.75, 0.5 and 0 on the learned directional second differences. Keep Bayer guidance, bounds, calibrated lens offsets, blur, detector thresholds and 512/128 layout fixed. Compare width, RGB midpoint spread and the largest bright excursion across five registered DSCF3689 rows. Check the unity replay against the original linear output. The default remains 1.
- **Throughput.** Compare 448/32 for General28 and 416/32 for Directional with matched 384/32 controls. These use 588, 713 and 850 tiles respectively on the padded 11,680 × 8,768 frame. Directional’s 384 px stride preserves 128 px pool alignment away from the final boundary. The static export accounts for partial trailing windows. The GPU trial compares FP16 TensorRT against FP32, times graph replay on and off twice per scene, and checks identical RGB16 hashes within each layout. It also captures lamp transfer, origin shifts and fixed native outputs against 384/32. Different layouts can change pixels.
- **Interpretation.** The 30 s target includes CLI startup, RAW decoding and TIFF writing on both cached 102 MP inputs. A faster tile layout still needs visual inspection. Optional inference failures are logged independently so training can continue.

## Training order

Each [recipe](../../../configs/nafnet-detail.json) starts from the Directional 24k EMA with SHA256 `1865f12d5c51ecc9f28da2a3e2e8f1376f6d84a786749515e9003eb1ec723364`. All inherit General28’s retained blocks, seed, 3,944 ordinary photo updates, peak rate 0.00006, 12,000 updates and batch of 24. Only Pairs28 changes the independent background count on strand batches. The [losses](../../../scripts/nafnet_refinement.py) add no inference layers.

| Trial and CPU check | Change from General28 | Main measurements |
| --- | --- | --- |
| [Anchor28](anchor28-cpu.jsonl) | Keep half the original teacher output and feature weights after step 6,000 only on photo batches. Other non-optical batches finish fading by 8k. Optical batches receive no teacher loss. | Late ordinary PSNR, camera scores and high ISO |
| [Pairs28](pairs28-cpu.jsonl) | Use two states of one background with two independent reads each. Couple shot, read and tail draws between matching states. Keep the signed change and leakage losses. Add within-state repeat risk with coefficient 0.12. Vary pitch, blur, curvature, isolated strands, gaps and local photographic texture. | Both wire directions under both profiles, intact and missing segments, distant leakage, fur and rooftop spokes |
| [Noise28](noise28-cpu.jsonl) | Mix the existing four-read loss equally with risk grouped by clean local brightness and texture. Normalize by shot plus read variance with a small floor. Keep mean error, random variation and coarse fluctuations separate in the loss. Limit relative weights to 0.5–2 before support weighting. | High ISO and shadow PSNR, six-read bias and variance, flat color noise, IFC sky and true texture |
| [Profile28](profile28-cpu.jsonl) | Add 0.025 times the worst 5% of nine-sample RGB profiles along target edge normals. Use slope centroid and spread, direct shape and out-of-range excursions. Apply 75% to the final optical result and 25% to the proposal before bounds. | All five plaque rows, alignment, small lettering, slants, tapered tips, highlights and halos |

Brightness breaks are 0.005 and 0.04 in linear camera RGB. A local high-pass energy above 0.04 in units of sensor variance defines texture. The groups use clean targets. The new controls are hypotheses. A real-camera noise fit or a longer combined run would need further evidence.

## Verification and review

The archived trainers use revision `6e7ebafd`. CPU synthetic checks used 48 px patches, finite losses and gradients for repeat, fine detail and optics. The 416 and 448 px CPU optical forwards and static ONNX checks used the real EMA weights. GPU gradient checks at 256 and 320 px precede each new run. Previews are scheduled at 100, 3k, 6k and 9k. The optimizer saves every 500 steps.

At 12k the queue runs the normal numerical and native suite, pairs the scores with General28 and times the standard export paths. Training completion, numerical evaluation and actual visual inspection have separate records. The registered captures and siblings remain outside training. No public inference setting changed.

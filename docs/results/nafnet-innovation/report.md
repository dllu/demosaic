# Learned Bayer residual and full optical replay

December 30, 2026. The [first queue change](priority-handoff.json) advanced these two runs from their [original position](queue.json). Both finished. The [current queue](../../nafnet-detail.md#operation) is testing encoder depth. [Quality 2](../../current-model.md) remains preferred.

## Completed pair

Both 12k EMAs have full photo and camera results, [native comparisons](../native-nafnet-innovation-012000/cab-comparison.png) and repeated 102 MP exports. Photo scores are in dB at zero lens prior. Times are GB10 means with 384 px tiles, 32 px overlap and optical CUDA Graph replay.

| Endpoint | Full427 | Ordinary | Known | Unseen | Cab / platform, s | Including CLI, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Generalbase](../native-nafnet-generalbase-012000/report.md) | 37.327 | 37.358 | 54.048 | 53.740 | 28.85 / 28.80 | 29.39 / 29.36 |
| [Innovation](../native-nafnet-innovation-012000/report.md) | 37.328 | 37.359 | 54.079 | 53.758 | 30.58 / 30.24 | 31.15 / 30.76 |

The learned head costs 1.73 and 1.44 s. Its [ordinary-photo gain](../nafnet-depth/paired-dec30.json) is 0.0015 dB with a paired 95% interval of −0.0005 to +0.0042 dB. It slightly improves calibrated sharp-target PSNR, from [35.045](../native-nafnet-generalbase-012000/optical.json) to [35.068 dB](../native-nafnet-innovation-012000/optical.json) on 128 examples. The limited gains and missed speed target favor the simpler Generalbase head for the depth comparison.

From 6k to 12k, ordinary PSNR on the same 80 inputs fell 0.018 dB on Generalbase and 0.013 dB on Innovation. Both reduce synthetic wire leakage by about half versus Multiscale. Weak left crossings, colored points and overshoot away from the central star row remain. See the [plaque and fence review](../native-nafnet-innovation-012000/report.md#ochanomizu-fences).

## Matched training design

Both [recipes](../../../configs/nafnet-detail.json) start independently from Directional 24k. Each uses Mosaic's five scales, 96 px overlapping pooling, FiLM and auxiliary clean Bayer supervision. Both restore 3,944 ordinary photo updates in 12k, with 3,000 optical, 1,440 measured pairs, 1,414 repeat, 1,242 strand, 360 PixelShift, 360 native and 240 flat batches. Each batch has 24 examples. The first 10k use 256 px and the last 2k use 320 px.

[Geometry](../../../scripts/nafnet_detail_data.py) samples a full half-turn, arbitrary relative angles from 12° to 168°, varying pitch and optionally curved strands with local interruptions. The two arms share draws, labels, seed and schedule. The protected cameras and siblings stay excluded. The change from Mosaic combines sampling and geometry. Compare the following two arms to isolate the learned correction.

- **Generalbase** retains the standard directional output.
- **Innovation** projects that output back to the Bayer sites using a Gaussian approximation of the supplied excess blur and the displaced detector grid. The [2,016-parameter head](../../../src/demosaic/innovation.py) applies local learned filters at two spacings to the noise-normalized discrepancies. The RGB estimate, phase, blur and displacement control the coefficients. Its additive path has no bias, so exact agreement gives zero change. A half-code dead zone absorbs roundoff. Saturated sites and ADC-only examples retain the existing output.

The consistency check is relative to the modeled sensor response and read-corrected observations. Wrong optical metadata or noise can still create false detail. The bound on this local correction does not constrain the entire trunk. Check ordinary photos, shadows, repeats, false crossings, star alignment, ringing and all 37 registered cases before considering release.

[CPU checks](cpu-checks.jsonl) found identical starting optical outputs, exact checkpoint reload and nonzero gradients in the learned head. [Tests](../../../tests/test_nafnet_innovation.py) also exercise a nonzero readout, all four CFA patterns, clipped samples and displacement. The [supervisor](../../../scripts/run_nafnet_reconstruction.py) checks GB10 gradients and throughput before training. Both runs reach their first scheduled EMA at 3k before either advances to 6k and 12k. At 3k, non-optical training still uses teacher guidance. The preview omits lens conditioning. It can flag regressions but cannot settle the sharpness or CA comparison. The trainers are frozen at `1fa2a18911920f03a56ee589400d0987916d64c7`. Use [the queue instructions](../../nafnet-detail.md#operation) for recovery.

## Paired 3k preview

[Generalbase](nafnet-generalbase-003000.json.gz) and [Innovation](nafnet-innovation-003000.json.gz) score 37.50676 and 37.50673 dB on ordinary noise on the same 16 development photos. On the small known and unseen camera previews Innovation leads by 0.0171 and 0.0136 dB. The paired inputs have matching hashes. The [12k results](#completed-pair) retain a small camera lead for Innovation.

## Generalbase at 6k

The EMA gained 0.0124 dB from 3k across 80 ordinary observations, improving 13 of 16 photo means. On the same inputs at 6k it beats FiLM on 14 of 16 and Multiscale on all 16. Compact still leads on all 16. Shadows and ISO 12800 account for little of the improvement over FiLM. Known camera PSNR fell 0.060 dB from 3k while unseen gained 0.014 dB. All rows below use matching input hashes and zero lens prior. These are development scores in dB.

| 6k preview | Ordinary | Shadows | ISO 12800 | Known | Unseen |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Generalbase](nafnet-generalbase-006000.json.gz) | 37.519 | 40.155 | 33.752 | 55.254 | 52.582 |
| [Innovation](nafnet-innovation-006000.json.gz) | 37.514 | 40.153 | 33.748 | 55.291 | 52.568 |
| [Compact](nafnet-compact-006000.json.gz) | 37.547 | 40.178 | 33.779 | 55.286 | 52.564 |
| [FiLM](nafnet-film-006000.json.gz) | 37.496 | 40.153 | 33.748 | 55.262 | 52.573 |
| [Multiscale](nafnet-multiscale-006000.json.gz) | 37.489 | 40.143 | 33.730 | 55.266 | 52.619 |

These 6k scores do not reliably predict the endpoint. On the [same 80 inputs at 12k](../nafnet-depth/matched.json), Compact gained 0.015 dB from 6k, FiLM lost 0.026 dB and Multiscale lost 0.015 dB. Those schedules differ in several ways. The [new 28-block pair](../nafnet-depth/report.md#matched-training-trials) varies just the peak learning rate.

## Speed and numerical checks

- **Full CUDA Graph.** The directional network shares the read correction across heads and caches constant Malvar and green interpolation kernels. The opt-in graph passes lens offsets as a changing tensor input. [Three synthetic 384 px tiles](replay.json) matched exactly on the GB10, including opposite displacement fields. [Eager](cab-eager.json) and [graph](cab-graph.json) RGB16 TIFFs for the two-tile DSCF3842 ROI `[768,6368,448,320]` were byte-identical, SHA256 `54d55ca0c48f58b16ea2ecacaa4b4efa20e34667c8a204b194408221fc753a63`. Both used the same 384/32 TensorRT engine, ISO 6400 conditioning and embedded lens prior. The ROI timings include capture overhead and concurrent GPU use. See [full-frame timings](#full-frame-timings) below.
- **Compilation.** [Inductor on the pre/post path](compiled-final.json) reached 0.000291 RMS difference on the bright random tile, above the probe’s 0.0001 tolerance. Graph replay added zero further error. Compilation stays out of the timed exports.
- **FP8 sensitivity.** [Simulating E4M3](fp8.json) on weights and activations in 48 deep 1×1 convolutions reduced mean ordinary sRGB PSNR by 0.0042 dB on 16 development photos, with 13 lower. Shadows lost 0.0057 dB. Fixed maxima came from 16 separate synthetic examples. This CPU test leaves native FP8 speed, real-data calibration and wider quality coverage open. [Exact probe source](precision-source.py.gz) · [Current script](../../../scripts/probe_nafnet_e4m3.py)

The [tile probe](../../../scripts/probe_nafnet_tile.py) accepts `--graph` and the checkpoint's matching `--engine-dir`. The [full export timer](../../../scripts/time_native_raw_export.py) accepts `--local-pass --narrow-overlap --native-optical-graph`. The comparison checks both TIFF identities and engine usage. Local receipts are under `.cache/unified-v11/dec26/optical-replay/`.

## Full-frame timings

These earlier GB10 measurements used [FiLM 12k](../native-nafnet-film-012000/report.md) on December 29, 2026. Each block runs Quality, FiLM twice, then Quality on one 11,662 × 8,746 RAW. Both FiLM paths use the same FP16 TensorRT trunk, 850 tiles at 384 px with 32 px overlap, one tile per batch, ISO 6400 and the embedded lens prior. Graph replay captures the complete tile computation. The baseline dispatches the same operations normally. The project training process was paused.

The first cab comparison coincided with other GPU use. Its Quality controls changed from 45.60 to 35.08 s without replay and from 33.46 to 30.54 s around the graph run. The full cab comparison was repeated under the same lock. Both attempts are preserved. Compare the repeat and the platform separately. The Quality controls indicate load drift and cannot correct its effect exactly.

Times in seconds include reading the RAW and writing the 16-bit RGB TIFF. The last column also includes launching and exiting the CLI process.

| Scene and policy | Quality before / after | FiLM exports | FiLM mean | CLI mean |
| --- | ---: | ---: | ---: | ---: |
| [Cab, initial baseline](full-cab-eager.json) | 45.60 / 35.08 | 45.57 / 42.04 | 43.80 | 44.34 |
| [Cab, initial graph](full-cab-graph.json) | 33.46 / 30.54 | 32.34 / 28.56 | 30.45 | 30.98 |
| [Cab, repeat baseline](full-cab-eager-repeat.json) | 30.93 / 30.60 | 32.14 / 31.44 | 31.79 | 32.36 |
| [Cab, repeat graph](full-cab-graph-repeat.json) | 30.74 / 31.06 | 28.83 / 28.71 | 28.77 | 29.33 |
| [Platform, baseline](full-platform-eager.json) | 30.79 / 30.50 | 31.33 / 31.26 | 31.29 | 31.86 |
| [Platform, graph](full-platform-graph.json) | 30.79 / 30.33 | 28.89 / 28.73 | 28.81 | 29.37 |

On the cab repeat, replay saved **3.02 s (9.5%)** while the paired Quality mean increased by 0.14 s. On the platform it saved **2.48 s (7.9%)** while the Quality mean decreased by 0.08 s. All four graph CLI runs in these two comparisons finished in 29.25–29.49 s. These are two runs per policy on each of two inputs, in fixed order on a shared desktop. The initial slowdown shows how easily contention can consume that margin.

The engine, source and checkpoint hashes match the [earlier cab](../native-nafnet-film-012000/local32-cab.json) and [platform](../native-nafnet-film-012000/local32-platform.json) measurements. Every FiLM output, including the initial batch, reproduced its scene’s earlier RGB16 TIFF byte for byte. All 850 tiles used the engine in each export. The graph receipts record one capture and the baselines zero. These checks establish parity at the timed layout on DSCF3842 and DSCF3879. The [native reviews and triplets](../native-nafnet-film-012000/report.md#native-comparisons) use a different 512/128 layout. FiLM still loses ordinary-photo PSNR and misses fine crossings. Neither public mode changes.

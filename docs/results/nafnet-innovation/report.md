# Learned Bayer residual and full optical replay

December 28, 2026. The [supervisor](queue.json) is waiting for Combined and its numerical review. Neither new model has trained. [Quality 2](../../current-model.md) remains the recommendation. All inference results here use the existing [FiLM 12k EMA](../native-nafnet-film-012000/report.md), SHA256 `c1e407fec66b46a5ae988674b99a1af4c33f1b04b76883217145dd5616d29b7b`.

## Matched training design

Both [recipes](../../../configs/nafnet-detail.json) start independently from Directional 24k. Each uses Mosaic's five scales, 96 px overlapping pooling, FiLM and auxiliary clean Bayer supervision. Both restore 3,944 ordinary photo updates in 12k, with 3,000 optical, 1,440 measured pairs, 1,414 repeat, 1,242 strand, 360 PixelShift, 360 native and 240 flat batches. Each batch has 24 examples. The first 10k use 256 px and the last 2k use 320 px.

[Geometry](../../../scripts/nafnet_detail_data.py) samples a full half-turn, arbitrary relative angles from 12° to 168°, varying pitch and optionally curved strands with local interruptions. The two arms share draws, labels, seed and schedule. The protected cameras and siblings stay excluded. The change from Mosaic combines sampling and geometry. Compare the following two arms to isolate the learned correction.

- **Generalbase** retains the standard directional output.
- **Innovation** projects that output back to the Bayer sites using a Gaussian approximation of the supplied excess blur and the displaced detector grid. The [2,016-parameter head](../../../src/demosaic/innovation.py) applies local learned filters at two spacings to the noise-normalized discrepancies. The RGB estimate, phase, blur and displacement control the coefficients. Its additive path has no bias, so exact agreement gives zero change. A half-code dead zone absorbs roundoff. Saturated sites and ADC-only examples retain the existing output.

The consistency check is relative to the modeled sensor response and read-corrected observations. Wrong optical metadata or noise can still create false detail. The bound on this local correction does not constrain the entire trunk. Check ordinary photos, shadows, repeats, false crossings, star alignment, ringing and all 37 registered cases before considering release.

[CPU checks](cpu-checks.jsonl) found identical starting optical outputs, exact checkpoint reload and nonzero gradients in the learned head. [Tests](../../../tests/test_nafnet_innovation.py) also exercise a nonzero readout, all four CFA patterns, clipped samples and displacement. The [queued service](../../../scripts/run_nafnet_reconstruction.py) checks GB10 gradients and throughput before training. The trainers are frozen at `1fa2a18911920f03a56ee589400d0987916d64c7`. Use [the queue instructions](../../nafnet-detail.md#operation) for recovery.

## Speed and numerical checks

- **Full CUDA Graph.** The directional network shares the read correction across heads and caches constant Malvar and green interpolation kernels. The opt-in graph passes lens offsets as a changing tensor input. [Three synthetic 384 px tiles](replay.json) matched exactly on the GB10, including opposite displacement fields. [Eager](cab-eager.json) and [graph](cab-graph.json) RGB16 TIFFs for the two-tile DSCF3842 ROI `[768,6368,448,320]` were byte-identical, SHA256 `54d55ca0c48f58b16ea2ecacaa4b4efa20e34667c8a204b194408221fc753a63`. Both used the same 384/32 TensorRT engine, ISO 6400 conditioning and embedded lens prior. Full 102 MP exports on both scenes are queued under the GPU lock. The ROI timings include capture overhead and concurrent GPU use.
- **Compilation.** [Inductor on the pre/post path](compiled-final.json) reached 0.000291 RMS difference on the bright random tile, above the probe’s 0.0001 tolerance. Graph replay added zero further error. Compilation stays out of the timed exports.
- **FP8 sensitivity.** [Simulating E4M3](fp8.json) on weights and activations in 48 deep 1×1 convolutions reduced mean ordinary sRGB PSNR by 0.0042 dB on 16 development photos, with 13 lower. Shadows lost 0.0057 dB. Fixed maxima came from 16 separate synthetic examples. This CPU test leaves native FP8 speed, real-data calibration and wider quality coverage open. [Exact probe source](precision-source.py.gz) · [Current script](../../../scripts/probe_nafnet_e4m3.py)

The [tile probe](../../../scripts/probe_nafnet_tile.py) accepts `--graph` and the checkpoint's matching `--engine-dir`. The [full export timer](../../../scripts/time_native_raw_export.py) accepts `--local-pass --narrow-overlap --native-optical-graph`. The queued comparison checks both TIFF identities and engine usage. Receipts go to `.cache/unified-v11/dec26/optical-replay/`.

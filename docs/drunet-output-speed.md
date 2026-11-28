# Faster FP32 DRUNet input and output on the GB10

For more throughput at 64-pixel overlap, 1152-pixel tiles reduce the neural input from 136.31 to 116.79 MP. Highlight recovery improves on average, with some low-noise texture costs. [Larger-tile timing and native comparisons](gb10-tile-geometry.md)

The input and output kernels together save **9.82% of the V120 tile loop and 9.88% for Corpus 100k** on the standing 102 MP frame, preserving every RGB16 code. Use the existing FP16 command with cached TensorRT engines. [Setup](v120-tensorrt.md#run-it) · [Current timings and verification](#combined-input-and-output-convolutions)

## Combined input and output convolutions

The compiled path now also computes the input convolution together with the projection of the Bayer measurements. It reads normalized RGB and noise directly, uses 36 FP32 fused multiply-adds in the original row/column/channel order, then adds the independently accumulated measurement projection. This produces one 64-channel tensor for the trunk. The separate convolution, projection and intermediate 64-channel sum previously required additional memory traffic. [Implementation](../src/demosaic/projection_cuda.py)

| 102 MP on GB10 | Before both changes | Both kernels | Paired reduction, 95% interval | Standalone restore | CLI through RGB16 write |
| --- | ---: | ---: | ---: | ---: | ---: |
| V120 Small | 18.111 s | 16.333 s | 9.82% [9.53%, 10.09%] | 17.04 s | 20.17 s |
| Corpus 100k | 17.852 s | 16.089 s | 9.88% [9.52%, 10.21%] | 16.94 s | 20.15 s |

The comparison alternated both implementations on each of the 130 four-tile batches. Both used the same cached plans, Bayer projection, FP16 policy, noise and overlap. CUDA events measured each TensorRT engine call, including any input layout conversion, in both implementations. On V120 those engines alone took **10.21 s for the DRUNet trunk and 2.39 s for the DINO backbone** across the frame. At this tile size the DRUNet trunk alone exceeds the ten-second target. [V120 batch measurements](results/combined-rgb-head-v1/v120-joint-paired.json) · [Corpus batch measurements](results/combined-rgb-head-v1/corpus-joint-paired.json)

With the ordered output kernel already enabled, adding the combined input saved a further 0.62 s for V120 and 0.62 s for Corpus in separate paired measurements. Standalone peak PyTorch CUDA allocation fell from 1.99 GB before either change to 1.59 GB with the output kernel and **1.27 GB with both**. The sidecar fields `tensorrt.combined_fp32_head` and `tensorrt.ordered_fp32_tail` record kernel availability. Models with additional spatial, frequency or global RAW input offsets keep their original input addition order. [Input-stage timing and memory](results/combined-rgb-head-v1/summary.json)

The full replay checked **54,744,055,808 FP32 input features per checkpoint** across the 3,162 fixed photo and camera batches. All feature values and scores matched the prior compiled implementation. The unguarded TIFFs for both models, the guarded V120 TIFF, editable DNG and edited JPEG matched at every channel. A 102 MP V120 ADC-only export with the optional detail stage also matched every stored RGB16 code, and the 600×960 CLI benchmark returned its previous FP32 image hash. [Export audit](results/combined-rgb-head-v1/exports.json) · [ADC and benchmark checks](results/combined-rgb-head-v1/auxiliary.json)

The native triplets and both standing GFX families shown below were checked again with both kernels. All four exact-target crops, eight main-scene crops and eight cab-mesh crops across the two models reproduced the earlier display pixels. [V120 review](results/combined-rgb-head-v1/v120-native.json) · [Corpus review](results/combined-rgb-head-v1/corpus-native.json) · [Source bindings and frozen evidence](results/combined-rgb-head-v1/publication.json)

## Output convolution alone

The final DRUNet convolution reads the FP16 hidden activation and its FP32 skip connection together. On the 102 MP GFX100S platform frame this saved **1.20 s for V120 Small and 1.16 s for Corpus 100k**, with every RGB16 output code identical to the previous compiled path. [Output-stage timing and quality receipts](results/ordered-rgb-output-v1/publication.json)

Each comparison uses the same checkpoint, cached TensorRT engines, four-tile batches, 512-pixel tiles, 64-pixel overlap and automatic TIFF headroom. Each implementation processes every batch from the cached DSCF3879 RAF. Their order alternates across the 130 batches. The timed loop includes packing, neural inference, transfer and overlap blending. The interval resamples blocks of five consecutive batches 5,000 times.

| 101.996 MP on NVIDIA GB10 | Previous compiled tile loop | New tile loop | Reduction, 95% interval | New standalone restore | CLI including setup, decode and TIFF |
| --- | ---: | ---: | ---: | ---: | ---: |
| V120 Small EMA | 18.114 s | 16.919 s | 6.60% [5.42%, 7.78%] | 18.00 s | 21.29 s |
| Corpus 100k EMA | 17.801 s | 16.639 s | 6.53% [6.19%, 6.85%] | 17.41 s | 20.60 s |

Each standalone restore used cached engines and its own process. PyTorch peak CUDA allocation fell from 1.99 to **1.59 GB** for each model. TensorRT manages additional memory outside that counter. Both versions of each independently accumulated paired result reproduced the corresponding full TIFF at the same headroom. The 100 MP in ten seconds goal remains open. [V120 timing pairs](results/ordered-rgb-output-v1/v120-paired.json) · [Corpus timing pairs](results/ordered-rgb-output-v1/corpus-paired.json)

## Why the output matches

The original output stage materialized 64 FP32 feature channels from the FP16 hidden output, added the native FP32 features, then applied a 3×3 convolution to produce three RGB channels. The new kernel adds the skip as it reads each neighborhood, accumulating in FP32 across 64 channels for each of nine row-major filter positions. It writes only RGB. Zero padding uses native sensor coordinates at each tile edge. The previous cuDNN tail on the GB10 uses this same accumulation order.

On four representative 512-pixel V120 tiles, the previous addition and convolution took 12.79 ms. Letting PyTorch promote the addition directly took 10.28 ms. The ordered fused calculation took **4.18 ms**, reproducing every output value. A two-pass variant took 2.85 ms, but rounding nine separate partial sums changed the normalized RGB by up to 8.94e−7. We retained the ordered calculation. Feature-returning models, eager calls, FP32-guarded tiles and DINO-bypass tiles keep their usual output path. The sidecar field `tensorrt.ordered_fp32_tail` records kernel availability. The existing cached plans can be reused. [Kernel](../src/demosaic/drunet_cuda.py) · [Frozen screens and panel rows](results/ordered-rgb-output-v1/evidence.tar.xz)

## Photo and camera quality

The fixed evaluation replays 3,162 batches per checkpoint. It compares all three FP32 RGB channels at the convolution output with the ordinary FP32 tail on the same hidden features. It also compares the rendered PSNR, two-stop recovery and measured-camera scores against the previously recorded TensorRT results. All 2,566,127,616 compared FP32 values per checkpoint and all recorded scores matched. The seven-condition photo panel contains 427 photographs and four Bayer orders. The known and unseen camera panels contain 72 and 90 observations. [Per-panel counts](results/ordered-rgb-output-v1/summary.json)

The two native triplets below use unchanged 160×160 pixels at `[48,48,160,160]` in retained RGGB crops. Both use scene exposure ×4, shot/read `0.00008/2.56e−8`, black fraction 0.03, 16-bit ADC and display ×0.25. Each panel shows noisy Malvar, the restored auto-headroom TIFF decoded with the recorded scale, and the exact pre-clipping target through the same white balance and camera matrix. Fresh renders matched the displayed restoration pixels for both models on both sources.

**Dahlia ‘Moonfire’, V120 Small EMA** `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`. Petal shading survives, while some fine veins soften. Source by Dominicus Johannes Bergsma, CC BY-SA 4.0. [Source and crop provenance](results/v120-tensorrt-v1/native.json) · [V120 replay](results/ordered-rgb-output-v1/v120-native.json)

![Noisy dahlia, V120 TensorRT output and exact pre-clipping GT](images/v120-tensorrt-v1/dahlia-triplet.png)

**Saint François Xavier, Corpus 100k EMA** `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The robe retains the major folds but loses fine embroidery. Joseph-Marie Vien, CC0 source. [Source and crop provenance](results/v120-tensorrt-v1/corpus-native.json) · [Corpus replay](results/ordered-rgb-output-v1/corpus-native.json)

![Noisy robe, Corpus 100k TensorRT output and exact pre-clipping GT](images/v120-tensorrt-v1/corpus/median-triplet.png)

## Standing GFX comparisons

We compared every channel of both full DSCF3879 TIFFs against the matching checkpoint and previous compiled implementation. All 305,987,556 codes per model matched at nominal ISO6400, shot/read `0.00128/6.5536e−6`. At display ×4 the sky stays smooth, the building and coarse fence retain their main edges, and neighboring leaves still merge. DSCF3880 ISO100 is a separate qualitative reference. [Main standing crops](v120-tensorrt.md#standing-gfx-scenes)

Both left/right DSCF3842 cab ROIs also matched under both established noise profiles at display ×16. The nominal view retains mottling near the post and misses fine crossings. Transferring the DSCF3879 profile reveals more diagonal structure on the right. Both camera JPEGs and the independent DSCF3835 ISO100 AHD reference are included in the original native boards. The reference differs in aperture, shutter time and moving subjects. [Cab crops and profiles](v120-tensorrt.md#corpus-100k) · [Cross-camera gallery coverage](cross-camera-qualitative.md)

The guarded V120 TIFF reproduced every stored code of its prior export. The editable DNG reproduced every RGB16 code, and the darktable JPEG matched every decoded channel. The ICC profile differed only in its creation timestamp. [Guarded TIFF, DNG and JPEG verification](results/ordered-rgb-output-v1/exports.json)

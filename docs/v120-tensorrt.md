# Faster V120 and Corpus 100k inference on the GB10

At 1152 pixels and batch one, the GB10 processes the 102 MP frame in 88 tiles. Use 512 pixels and batch four for general work where fine detail matters. [Larger-tile speed, memory and native quality](gb10-tile-geometry.md)

With 512-pixel tiles, cached engines and fused FP32 input and output convolutions, V120 restores 102 MP in
**17.04 s** and Corpus 100k in **16.94 s**.
[512-pixel measurements, native crops and quality verification](drunet-output-speed.md)

In the first compiled implementation, V120 restored the 101.996 MP GFX100S platform frame in **19.27 s** using
cached TensorRT engines, with the same 512-pixel tiles, 64-pixel overlap and
four-tile batches as eager FP16. The matched tile loop took **18.42 s versus
25.85 s**, a 28.75% reduction. The fixed 427-photo mean moved from
37.04012 to 37.04002 dB. Corpus 100k also took 19.27 s with cached engines
and retained 25.775 dB on two-stop exposure recovery. The ten-second target
remains open. A faster FP32 measurement projection subsequently cut another
0.46–0.49 s from the paired tile loops. [Measurement projection review](#faster-fp32-measurement-projection) ·
[Corpus 100k results](#corpus-100k) ·
[Full receipts](results/v120-tensorrt-v1/publication.json) ·
[Frozen code and per-case measurements](results/v120-tensorrt-v1/evidence.tar.xz)

An optional FP16 first encoder stage further reduces tile-loop time at 1152 pixels for both models. At 512 pixels the same change slows V120 and speeds up Corpus. [Matched speed, fixed quality panels and both fence comparisons](gb10-encoder-precision.md)

## Run it

Use the ordinary project setup, then install the full TensorRT 11 Python
package in the same environment. The GB10 measurements used the CUDA 13
build below. [NVIDIA installation guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html)

```bash
source scripts/env.sh
uv pip install --python .venv/bin/python 'tensorrt-cu13==11.4.0.106'
.venv/bin/demosaic infer /mnt/external/demosaic/models/v120-final20000.pt photo.raf \
  /mnt/external/demosaic/output/photo.tif --precision float16 --fused-vst \
  --tile 512 --overlap 64 --batch-size 4 --tensorrt-cache .cache/tensorrt \
  --shot 0.00128 --read 6.5536e-6 --linear-headroom auto
```

The example uses the nominal ISO6400 noise prior for the tested frame.
Supply coefficients or a noise profile for your own RAW. The same cache
option works with `demosaic benchmark` and the [DNG exporter](dng-export.md).
The first invocation builds one plan for DRUNet's hidden layers and one
for DINO's four ConvNeXt stages. Use a cache you control. The key includes
the checkpoint digest, DINO revision, builder source digest, GPU, CUDA and
TensorRT versions, tile size and maximum batch. Subsequent runs verify
the plan hashes. The JSON sidecar records them and counts the tiles
actually evaluated by each engine. A fresh pair of 512-pixel engines took
60.23 s to build and load. That first frame took 82.36 s including setup and
TIFF output. Reusing the plans took 0.14 s of engine setup.

The sensor transform, DRUNet head and tail, DINO pyramid fusion and tile
blending stay in PyTorch. Convolutions in the compiled hidden stages use
FP16. The DRUNet middle skip and ConvNeXt normalization and residual sums
use FP32. With `--guard-highlights`, a bright tile still takes the eager
FP32 path. With `--skip-clipped-context`, a qualifying tile uses the eager
context-free trunk. Dynamic batches include the last partially filled batch.
[Builder](../src/demosaic/trt_graph.py) · [Runtime and cache](../src/demosaic/trt_inference.py)

## Timing and numerical precision

The V120 tests use EMA SHA256
`a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`.
On DSCF3879 at ISO6400, the paired test alternated which implementation ran
first on each of 130 batches. It included RAW packing, forward, transfer and
FP32 blending. Both accumulators reproduced their respective full CLI exports
in every stored channel. A five-batch block bootstrap put the reduction in
tile-loop time at 28.44–29.01%. [Paired batches and timing](results/v120-tensorrt-v1/paired.json)

| Measured operation | Time |
| --- | ---: |
| Cached V120 restore, including setup of the frame and final normalization | 19.27 s |
| Cached V120 TIFF command, including decode, checkpoint, engines and write, internal timing | 22.45 s |
| Cached DNG, edited JPEG and sidecar batch, including process startup and hashing | 31.80 s |
| Restore with the optional FP32 highlight guard | 50.92 s |

On the guarded run, 131 of the 520 tiles took the FP32 path and 389 used
both engines. Within five pixels of a RAW sample at or above 0.98, its
unit-scale TIFF differs from the IEEE FP32 reference by **0.054 DN16 RMS**,
with a maximum of three codes. Eager FP16 without guarding previously
differed by 2.551 DN16 RMS there. Guarding is useful when agreement with
FP32 near saturation matters. [Guarded comparison](results/v120-tensorrt-v1/guard-diff.json) ·
[Eager precision comparison](v120-guarded-precision.md)

The unguarded auto-scale TIFFs use slightly different headroom values,
2.717597 eager and 2.719251 compiled. After decoding each with its own
scale, RMS difference is 1.604 DN16 across 305,987,556 channel values.
The same cached plans produced identical TIFF samples on a repeat and
identical DNG samples through the batch exporter. A fresh engine build
differed from the first by 1.616 DN16 RMS and at most 527.31 DN16 on this
frame after decoding the respective scales. Keep the engine hashes with
reproducibility-sensitive results. [Build and export audit](results/v120-tensorrt-v1/exports.json)

For the eager-to-compiled comparison, the 99.9th percentile is at most nine DN16. The largest change is
589 DN16 in an above-white green channel at [8139,3003]. Viewed two stops
down, both render a similar purple central light and green fringe.
[Native outlier](images/v120-tensorrt-v1/peak.png) · [Frame comparison](results/v120-tensorrt-v1/frame-diff.json)

## Fixed photos and measured cameras

We replayed all 3,162 frozen batches with the compiled FP16 path and
fused inverse. The panels use the same source hashes, Bayer phases, noise
coefficients, scoring borders and targets as the earlier eager V120 audit.
The photo mean balances 427 sources. The camera rows score only measured
CFA positions. The two-stop row uses the original clean photograph before
synthetic clipping. [Panel results](results/v120-tensorrt-v1/panel.json)

| Panel | Eager FP16 | Compiled FP16 | Change |
| --- | ---: | ---: | ---: |
| 427 photos, seven conditions | 37.04012 | 37.04002 | −0.00010 dB |
| Known cameras, 72 observations | 54.31284 | 54.31309 | +0.00026 dB |
| Unseen cameras, 90 observations | 54.00815 | 54.00810 | −0.00005 dB |
| 427 overexposed photos, two-stop recovery | 25.12659 | 25.12629 | −0.00030 dB |

The largest individual photographic changes came from the same nearly
white sickle photograph with GRBG. The ISO1600 observation lost 0.05943 dB
and ISO100 gained 0.35129 dB. Photograph by ROCKY, CC BY-SA 4.0. The white field looks similar in the native
crops. [Largest loss](images/v120-tensorrt-v1/sickle-loss-comparison.png) ·
[Largest gain](images/v120-tensorrt-v1/sickle-gain-comparison.png) · [Source and exposure](results/v120-tensorrt-v1/outliers.json)

## Native exposure-recovery comparisons

Both triplets show noisy Malvar, compiled V120, and exact pre-clipping GT.
Both use the same RGGB ROI [48,48,160,160], shot/read 0.00008/2.56e−8,
scene exposure ×4 and display ×0.25, with the camera matrix and white balance
applied after decoding the auto-scaled RGB16 values. The dahlia keeps its
yellow petal shading but loses fine veins. The robe keeps its neutral folds
and softens its embroidery. Eager and compiled V120 look alike in both crops.
[Native provenance and all inference settings](results/v120-tensorrt-v1/native.json)

**Dahlia ‘Moonfire’**, Dominicus Johannes Bergsma, CC BY-SA 4.0.
[Eager and compiled comparison](images/v120-tensorrt-v1/dahlia-comparison.png)

![Noisy dahlia, compiled V120 and exact original](images/v120-tensorrt-v1/dahlia-triplet.png)

**Saint François Xavier**, Joseph-Marie Vien, CC0 source.
[Eager and compiled comparison](images/v120-tensorrt-v1/median-comparison.png)

![Noisy robe, compiled V120 and exact original](images/v120-tensorrt-v1/median-triplet.png)

## Standing GFX scenes

Across all eight native 160×160 views, the largest eager-to-compiled
display change was one sRGB8 code. In the full DSCF3879 frame at ×4,
the blank sky stays smooth, building wires and the coarse fence stay
connected, and foliage is still soft. The separately exposed DSCF3880 ISO100
AHD image provides a qualitative reference. [Sky](images/v120-tensorrt-v1/main-overcast-sky.png) ·
[Building](images/v120-tensorrt-v1/main-building-detail.png) · [Foliage](images/v120-tensorrt-v1/main-foliage.png) ·
[Chain-link fence](images/v120-tensorrt-v1/main-chain-link-fence.png)

For DSCF3842, we restored the 768-pixel cab context under both established
noise profiles. At ×16, the nominal profile leaves most fine crossings
indistinct. The transferred DSCF3879 profile shows more diagonal texture
on the right and incomplete crossings. Both implementations leave small
colored specks in the dark left crop. Each board includes the independent
DSCF3835 ISO100 AHD reference and both camera JPEGs. Aperture, exposure time
and motion differ. [Nominal left](images/v120-tensorrt-v1/mesh-nominal-fine-green-mesh-left.png) ·
[Nominal right](images/v120-tensorrt-v1/mesh-nominal-fine-green-mesh-right.png) ·
[Transferred left](images/v120-tensorrt-v1/mesh-profile3879-fine-green-mesh-left.png) ·
[Transferred right](images/v120-tensorrt-v1/mesh-profile3879-fine-green-mesh-right.png)

## Corpus 100k

Corpus 100k EMA SHA256
`87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`
also restored DSCF3879 in **19.27 s** with cached engines. The matching eager
CLI took 28.37 s. Including decode, load and write, the two commands took
22.57 s and 31.40 s. Creating fresh engines took 60.15 s and brought the
first export to 91.86 s. The cached export reproduced all 305,987,556 channel
codes from the first. Both used automatic headroom and the same ISO6400
prior, 512/64 geometry and batch four as V120. The clipped-context bypass
was enabled and selected zero tiles on this frame.
[CLI receipts, plan hashes and frozen evidence](results/v120-tensorrt-v1/publication.json)

Interleaving the two paths across all 130 batches reduced tile-loop time
from **25.81 s to 18.03 s**, a **30.17% reduction** (five-batch block 95%
interval 29.87–30.46%). Both independent accumulators reproduced their
respective full CLI exports. In camera-linear units the difference was
1.907 DN16 RMS, with a 99.9th percentile of at most ten DN16. The largest
difference, 717 DN16 in above-white green, occurs on a platform lamp.
Both restored versions show a pale center and yellow halo two stops down.
[Paired timing](results/v120-tensorrt-v1/corpus-paired.json) ·
[Frame comparison](results/v120-tensorrt-v1/corpus-frame-diff.json) ·
[Lamp crop](images/v120-tensorrt-v1/corpus/peak.png)

| Fixed panel, native DINO | Eager FP16 | Compiled FP16 |
| --- | ---: | ---: |
| 427 photos, seven conditions | 37.24744 | 37.24729 |
| Known cameras, 72 observations | 54.33719 | 54.33715 |
| Unseen cameras, 90 observations | 53.97850 | 53.97837 |
| 427 overexposed photos, two-stop recovery | 25.77566 | 25.77506 |

Both exact triplets below use the source, ROI, Bayer noise and display
settings specified for the V120 triplets above. The bright yellow petals
lose fine veins and the white robe retains a pink cast. In separate runs
on these two clipped inputs, the context bypass and the FP32 guard each
reproduced its corresponding eager output exactly.
[Panel replay](results/v120-tensorrt-v1/corpus-panel.json) ·
[Crop provenance and policy checks](results/v120-tensorrt-v1/corpus-native.json)

![Noisy dahlia, compiled Corpus 100k and pre-clipping GT](images/v120-tensorrt-v1/corpus/dahlia-triplet.png)

![Noisy robe, compiled Corpus 100k and pre-clipping GT](images/v120-tensorrt-v1/corpus/median-triplet.png)

Each of the eight standing native crops differs from eager by at most one
displayed code. On the main scene, the sky is smooth and the chain-link
diamonds stay connected. Foliage and the building truss look softer than in
the independently exposed ISO100 view. The nominal cab mesh has faint
diagonals on the right and almost no crossings on the left. The transferred
profile reveals more diagonals but misses many intersections. Both versions
retain a blue speck on the left. The boards use the same coordinates,
display transforms and independent references as the V120 comparisons.
[Sky](images/v120-tensorrt-v1/corpus/main-overcast-sky.png) ·
[Building](images/v120-tensorrt-v1/corpus/main-building-detail.png) ·
[Foliage](images/v120-tensorrt-v1/corpus/main-foliage.png) ·
[Chain-link](images/v120-tensorrt-v1/corpus/main-chain-link-fence.png) ·
[Nominal left](images/v120-tensorrt-v1/corpus/mesh-nominal-fine-green-mesh-left.png) ·
[Nominal right](images/v120-tensorrt-v1/corpus/mesh-nominal-fine-green-mesh-right.png) ·
[Transferred left](images/v120-tensorrt-v1/corpus/mesh-profile3879-fine-green-mesh-left.png) ·
[Transferred right](images/v120-tensorrt-v1/corpus/mesh-profile3879-fine-green-mesh-right.png)

## Faster FP32 measurement projection

Each Bayer pixel supplies a measurement in one color channel and a matching
CFA mask. Fifteen other inputs to V120's measurement projection describe
photometry, white balance and the camera matrix. They are constant within
each tile. The cached inference path now uses this structure to evaluate
the 21-to-64-channel projection in FP32. On four 512-pixel tiles, its
median time fell from 5.72 to **1.38 ms**. The full four-tile forward fell
from 132.34 to 128.16 ms on average.

The kernel rounds the measured product before adding the mask, accumulates
the remaining inputs in channel order and adds bias last. Combining the
first multiply and add in the pilot produced a small activation difference
and changed final camera RGB by up to 28.95 DN16 on those inputs. The
released version reproduced the dense projection there. The sidecar's
`anchored_fp32_projection` field records availability. Guarded FP32 tiles
and tiles bypassing DINO use the ordinary projection. The specialized
kernel requires Triton and a full-resolution, physically anchored trunk
with uncentered camera-matrix conditioning. [Kernel](../src/demosaic/projection_cuda.py)

| Matched GB10 tile loop, 102 MP | Dense FP32 | Specialized FP32 | Time saved, block 95% interval |
| --- | ---: | ---: | ---: |
| V120 | 18.47 s | 18.01 s | 2.49% (2.16–2.84%) |
| Corpus 100k | 18.27 s | 17.78 s | 2.66% (2.36–3.00%) |

Each row alternates the two implementations over the same 130 batches, with
identical cached DRUNet and DINO plans and separate FP32 accumulators. Both
102 MP exports reproduced all 305,987,556 RGB16 channel values and their
original headroom scales. The projection also reproduced the two native exact
highlight crops and all eight standing GFX views for each checkpoint. The
triplets and real comparisons above therefore apply to this path as well.
[V120 paired measurements](results/anchored-projection-v1/v120-paired.json) ·
[Corpus 100k paired measurements](results/anchored-projection-v1/corpus-paired.json) ·
[V120 native audit](results/anchored-projection-v1/v120-native.json) ·
[Corpus 100k native audit](results/anchored-projection-v1/corpus-native.json).

In separate cached CLI runs, restoration took 18.75 s for V120 and 18.74 s
for Corpus 100k. Including decode, model and engine load and TIFF output, the
commands took 21.94 s and 21.97 s, respectively. During numerical verification
we compared all 109,488,111,616 FP32 projection values across 3,162 canonical
batches per checkpoint. Every value and all recorded photo, highlight-recovery
and measured-camera scores matched the preceding implementation on this
GB10. The guarded V120 TIFF and edited linear DNG also matched their previous
exports in every stored image channel. The DNG carries the requested XMP.
[Fixed-panel, CLI and timing summary](results/anchored-projection-v1/summary.json) ·
[Guarded TIFF, DNG and JPEG audit](results/anchored-projection-v1/exports.json) ·
[Source bindings and frozen evidence](results/anchored-projection-v1/publication.json).

The benchmark CLI now uses the same channel-layout preparation and pinned
checkpoint upload as tiled inference. In separate GB10 processes with a
cached V120 snapshot, checkpoint setup fell from 31.27 s to 1.93 s.
The 600×960 benchmark returned the same FP32 image hash in both runs.
That startup cost is separate from the timed tile loop.
[CLI startup check](results/anchored-projection-v1/benchmark-staging.json)

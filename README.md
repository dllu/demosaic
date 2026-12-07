# Demosaic

Turn a noisy Bayer RAW photo into a full-resolution, 16-bit RGB image. Demosaic estimates the two missing colors at each sensor pixel and removes noise in the same pass. It writes a linear TIFF for editing and can also make an sRGB TIFF for viewing.

| Mode | When to use it |
| --- | --- |
| **Fast** (default) | A 100–102 MP photo in about **8–9 seconds** on an NVIDIA GB10, including decoding and writing the TIFF, with cached TensorRT engines. Keeps the original sensor resolution. |
| **Quality** | A larger network for fine texture. The 102 MP train photo below took **32 seconds** on the same GB10. It scored **37.25 vs 36.63 dB** for Fast across 427 held-out photos. Both can soften very faint wires. |
| **Spectral CA** | Recovers both wire directions in the ISO 6400 cab mesh in **29 seconds** for 102 MP on the GB10. Some openings look rounded and wires can continue past a boundary. [Native crops](docs/comparisons/spectral-ca/README.md) · [Higher-SNR boundary model](docs/comparisons/spectral-boundary/README.md) · [Single-pass optics and texture leakage](docs/comparisons/ca-optical-inverse/README.md) |
| **Direct CA** | Reduces lateral color fringing and preserves star shading. Quality retains more faint structure at high ISO. [Native plaque, shaded lettering and wreath](docs/comparisons/direct-ca/README.md) |
| **Unified** (research) | One 33.03M sensor-frame DRUNet sharpens the plaque and reduces distant highlight interference. Quality has higher general SNR. The left cab mesh stays weak. [Packaged model](docs/comparisons/unified-frame/README.md#completed-a100-run) · [Newer decoders on the plaque and cab mesh](docs/comparisons/unified-frame/single-decoder-comparison.md) · [Photo and camera scores through NAF-X 10k and NAFNet 2k](docs/performance-history.md) |

[Timings on nine real RAWs](docs/native-corpus-budget.md) · [Model tradeoffs and benchmark conditions](docs/current-model.md) · [Night sky](docs/comparisons/ifc/README.md) · [Clipped ornament lights](docs/comparisons/clipped-lights/README.md)

## Setup and inference

Use Linux, Python 3.12+, `uv` and a CUDA 13-compatible NVIDIA driver for Fast. Install ExifTool for camera and ISO metadata. For Fast, Quality or Spectral CA, request access to Meta’s gated DINOv3 encoder and set `HF_TOKEN` or run `.venv/bin/hf auth login` after installation. Direct CA and Unified ship their own weights. [Encoder access](https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m)

```sh
git clone --filter=blob:none --sparse https://github.com/dllu/demosaic.git
cd demosaic
git sparse-checkout set src third_party
uv sync --locked --extra fast

.venv/bin/demosaic infer photo.raf photo-linear.tiff --preview photo-srgb.tiff
.venv/bin/demosaic infer photo.raf photo-quality.tiff --mode quality
```

For Spectral CA and Direct CA, install `uv sync --locked --extra ca`. Use `--mode unified` for the standalone signed-GAT model. Fast and Quality weights download on first use. Fast also builds GPU-specific engines on the first run. Later runs reuse them. Quality works with the base install (`uv sync --locked`) and can run on CPU. The command estimates noise from the photo and records the coefficients, checkpoint and TIFF highlight scale in a JSON sidecar. [Weights](https://github.com/dllu/demosaic/releases/tag/models-1) · [Installation, noise profiles, crops and output formats](docs/usage.md)

## Calibrated CA on a train plaque

![Native stars and date from geometric Quality, Direct CA, Unified, and the camera JPEG](docs/results/unified-frame-v7/readme-plaque.png)

DSCF3689, ISO 250. The RAW panels show 146×78 native pixels at (8944, 3567), at +2 EV. The same-exposure Provia JPEG retains its original rendering. [Whole plaque and star profiles](docs/comparisons/unified-frame/README.md#completed-a100-run) · [Exact noisy, denoised and target crops](docs/results/unified-frame-v7/triplets.json)

## Ochanomizu at ISO 6400

These are two different fences at the same station, photographed with a Fujifilm GFX100S. On the **platform fence** (top), RawNIND turns the wires into rows of beads. Fast retains the diamonds with some breaks. Quality follows the thin wires more continuously. On the **much darker cab mesh** (bottom), Fast smooths away most crossings. RawNIND and Quality retain fragments of the diagonals. Darktable uses AMaZE and its profiled wavelet denoiser in both rows.

![Native crops of the platform fence and cab mesh, each comparing darktable, RawNIND, Fast, Quality and the ISO 100 reference](docs/comparisons/smooth-sky/fences.png)

Each cell spans 160×160 sensor pixels. The platform crop is DSCF3879 at (2240, 6000), displayed at +2 EV. The cab crop is DSCF3842 at (1026, 6449), displayed at +4 EV. Each ISO 100 reference is a separate, longer exposure at f/5.6. [Platform crops](docs/comparisons/smooth-sky/platform.png) · [Both cab regions](docs/comparisons/smooth-sky/cab.png) · [Classical and RawNIND settings](docs/comparisons/fence-replay.md)

![Native left and right cab mesh showing Quality, original Direct CA, released Spectral CA and the separate ISO 100 reference](docs/results/spectral-ca-measured-v1/cab-native.png)

Spectral CA recovers 71% and 66% of the reference contrast on the left, and 93% and 90% on the right, at nominal ISO 6400 and +4 EV. The left crop is at (806, 6489), the right at (1026, 6449). Some intersections still appear dotted. [Per-direction contrast, exposure, checkpoint and both camera JPEGs](docs/comparisons/spectral-ca/README.md)

## Two crops with exact targets

Here the clean RGB pixels are known. Fast and Quality preserve bark fissures and individual hairs that RawNIND blurs. Some of the finest fur still merges together. The rows use the same frozen Bayer observations for every method, with simulated ISO 12800 noise, a 160×160 crop at (48, 48) and no display exposure lift.

![Native bark and fur crops showing noisy input, RawNIND, Fast, Quality and the exact target](docs/comparisons/smooth-sky/bark-fur.png)

Bark by Derek Ramsey (CC BY-SA 2.5), raccoon by Korall (CC BY 3.0). [Credits, transformations and crop scores](docs/comparisons/fence-replay.md#bark-and-fur-with-exact-targets) · [Rooftops, brickwork and the fixed test set](docs/fixed-qualitative.md)

## Guangzhou IFC at night

The curved rim of the rooftop helipad is barely visible above the lit windows. RawNIND picks up the rim and leaves colored patches around the lit windows. Fast softens the rim. Quality separates the outer rail from several inner braces. In the open sky, darktable retains visible grain and Fast and Quality both produce a smooth field.

![Guangzhou IFC helipad and open sky at native scale, comparing darktable AMaZE with profiled wavelets, RawNIND, Fast and Quality. The first column shows the camera JPEG for the helipad and noisy RAW for the sky.](docs/comparisons/ifc/ifc-methods.png)

Each panel is 256×256 native pixels from DSCF5964 (GFX100S, ISO 2500). The RAW panels share a +4 EV display lift. Fast and Quality both use a denoising ISO of 700, estimated from the shadows in this exposure. The camera JPEG retains its own rendering. [Crop coordinates, processing settings and magnified sky texture](docs/comparisons/ifc/README.md)

## How it works

A Bayer sensor measures one color per pixel. Fast and Quality keep those measurements, interpolate an initial RGB tile, and use the estimated noise level to stabilize the signal. A frozen DINOv3 encoder reads a color preview. Its features guide a DRUNet encoder–decoder as it reconstructs RGB detail.

```mermaid
flowchart LR
    RAW["Bayer RAW"] --> N["Subtract black level and normalize each color"]
    N --> T["Native Bayer tiles + shot/read noise"]
    T --> A["Variance stabilization + Malvar interpolation"]
    T --> P["Color preview → frozen DINOv3"]
    A --> U["DRUNet restoration"]
    P --> U
    T -->|Measured samples| U
    U --> I["Invert stabilization and blend tiles"]
    I --> S["Reconcile smooth regions with measured Bayer values"]
    N --> S
    S --> O["16-bit linear camera RGB"]
```

Fast uses nine residual blocks, large tiles and a grain filter. Quality uses 28 blocks and smaller, overlapping tiles. A separate preview applies white balance, the camera color matrix and the sRGB transfer curve.

## What it learned from

The Commons training set contains **90,778** freely licensed photographs. Averaging in linear light gives cleaner targets. Synthetic noise produces paired examples where the desired RGB values are known. Camera RAW examples supply real sensor characteristics.

```mermaid
flowchart TD
    Q["Commons photos"] --> B["Linearize, average 4×4, crop and augment"]
    B --> C["Final 2×2 averaging → clean patch"]
    C --> S["Simulate exposure, camera color, Bayer sampling and shot/read noise"]
    P["Procedural textures and shapes"] --> S
    R["Low-noise camera RAW targets"] --> S
    S --> L["Train against the clean target"]
    M["Registered noisy / low-noise RAW pairs"] --> V["Train on valid measured sensor sites"]
    L --> W["Update restoration weights"]
    V --> W
```

[Download the Wikimedia image credits (CSV.gz)](docs/credits/wikimedia-qi.csv.gz) · [Credits, licenses and split counts](docs/credits/README.md) · [Architecture](docs/architecture.md) · [Training pipeline](docs/training-pipeline.md) · [Documentation](docs/index.md) · [Research archive](research/README.md)

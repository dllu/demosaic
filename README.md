# Demosaic

Turn a noisy Bayer RAW photo into a full-resolution, 16-bit RGB image. Demosaic estimates the two missing colors at each sensor pixel and removes noise in the same pass. It writes a linear TIFF for editing and can also make an sRGB TIFF for viewing.

| Mode | When to use it |
| --- | --- |
| **Fast** (default) | A 100–102 MP photo in about **8–9 seconds** on an NVIDIA GB10, including decoding and writing the TIFF, with cached TensorRT engines. Keeps the original sensor resolution. |
| **Quality** | A larger network for fine texture. The 102 MP train photo below took **32 seconds** on the same GB10. It scored **37.25 vs 36.63 dB** for Fast across 427 held-out photos. Both can soften very faint wires. |

[Timings on nine real RAWs](docs/native-corpus-budget.md) · [Model tradeoffs and benchmark conditions](docs/current-model.md)

## Setup and inference

Use Linux, Python 3.12+, `uv` and a CUDA 13-compatible NVIDIA driver for Fast. Install ExifTool for camera and ISO metadata. Both modes use Meta's gated DINOv3 encoder. Request access and set `HF_TOKEN` or run `.venv/bin/hf auth login` after installation. [Encoder access](https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m)

```sh
git clone --filter=blob:none --sparse https://github.com/dllu/demosaic.git
cd demosaic
git sparse-checkout set src third_party
uv sync --locked --extra fast

.venv/bin/demosaic infer photo.raf photo-linear.tiff --preview photo-srgb.tiff
.venv/bin/demosaic infer photo.raf photo-quality.tiff --mode quality
```

Weights download on first use. Fast also builds GPU-specific engines on the first run. Later runs reuse them. Quality works with the base install (`uv sync --locked`) and can run on CPU. The command estimates noise from the photo and records the coefficients, checkpoint and TIFF highlight scale in a JSON sidecar. [Weights](https://github.com/dllu/demosaic/releases/tag/models-1) · [Installation, noise profiles, crops and output formats](docs/usage.md)

## Ochanomizu at ISO 6400

Two 160×160 crops from a Fujifilm GFX100S photograph show the fine green fence beside the train cab. The columns show darktable **AMaZE + profiled wavelet denoising**, **RawNIND** (pre-upsampled), **Fast**, **Quality**, and an independent **ISO 100** exposure.

![Two native fence crops comparing darktable, RawNIND, Fast, Quality and the independent reference](docs/comparisons/ochanomizu.png)

At +4 EV the darktable crop retains visible grain. Fast smooths the dark panel. RawNIND and Quality retain more diagonal structure in the lower row, but the individual wire crossings are much clearer in the ISO 100 exposure. The reference differs in aperture, exposure time and motion. DSCF3842 origins (806, 6489) and (1026, 6449), shot/read 0.00128/6.5536e−6 for both project modes. [Full-size board, hashes, darktable settings and registration](docs/comparisons/README.md)

## Two crops with exact targets

The Almaty rooftop and Handorf brickwork have known clean pixels. Each row shows the same 160×160 crop before and after Fast restoration. The wheel spokes and timber frame survive while some mortar lines and rooftop markings merge.

![Noisy observation, Fast restoration and exact clean target for roofs and brickwork](docs/comparisons/exact-targets.png)

Nikolai Bulykin and Friedrich Haag, CC BY-SA 4.0. GRBG, capture ×0.125, display ×8, same noise coefficients as above. Local crop origins (286, 295) and (299, 314). Fast EMA SHA256 starts `8bc0a42f`. [Source pages, exact coordinates, checkpoint hash and render settings](docs/results/native-corpus-100k/step100000-grain1472/readme-gallery.json)

## How it works

A Bayer sensor measures one color per pixel. The model keeps those measurements, interpolates an initial RGB tile, and uses the estimated noise level to stabilize the signal. A frozen DINOv3 encoder reads a color preview. Its features guide a DRUNet encoder–decoder as it reconstructs RGB detail.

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
    I --> O["16-bit linear camera RGB"]
```

Fast uses nine residual blocks, large tiles and a final grain and smooth-field correction. Quality uses 28 blocks and smaller, overlapping tiles. A separate preview applies white balance, the camera color matrix and the sRGB transfer curve.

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

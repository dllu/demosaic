# Restoring a photograph

Give `demosaic infer` an ordinary 2×2 Bayer RAW and a destination ending in `.tif` or `.tiff`. The default **Fast** mode uses CUDA and TensorRT. **Quality** uses PyTorch, with FP16 on CUDA or FP32 on CPU. Both produce one RGB pixel per visible sensor pixel. X-Trans and monochrome sensors are unsupported.

## Install

The lockfile targets Python 3.12+ and CUDA 13 on Linux. Install ExifTool (the `libimage-exiftool-perl` package on Debian/Ubuntu) for RAW camera and ISO metadata. Request access to Meta's frozen feature encoder and authenticate with `hf auth login` after installation or set `HF_TOKEN`. [DINOv3 ConvNeXt-Small](https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m)

```sh
git clone --filter=blob:none --sparse https://github.com/dllu/demosaic.git
cd demosaic
git sparse-checkout set src third_party
uv sync --locked --extra fast
.venv/bin/demosaic infer photo.raf photo-linear.tiff --preview photo-srgb.tiff
.venv/bin/demosaic infer photo.raf photo-quality.tiff --mode quality
```

For Quality alone, use `uv sync --locked`. The sparse checkout skips the large research galleries. To install the release wheel directly, use a Python 3.12 virtual environment with a compatible PyTorch build. With `uv`:

```sh
uv venv --python 3.12
uv pip install --torch-backend=cu130 \
  'demosaic[fast] @ https://github.com/dllu/demosaic/releases/download/models-1/demosaic-0.2.0-py3-none-any.whl'
```

The first export downloads the chosen restoration checkpoint and the pinned DINOv3 weights. Fast also builds tile engines for the local GPU. The first engine build and priming export took about 109 s on the GB10. Subsequent launches reuse the plans. Disk caches must be writable. [Cold and warm timings](native-corpus-budget.md)

| Cache | Default | Override |
| --- | --- | --- |
| Restoration weights | `~/.cache/demosaic/models/{fast,quality}.safetensors` | `DEMOSAIC_MODEL_DIR` |
| TensorRT plans | `~/.cache/demosaic/engines` | `DEMOSAIC_ENGINE_DIR` |
| Frozen encoder | Hugging Face Hub cache | `HF_HOME` |

The first two defaults follow `XDG_CACHE_HOME` when set. For an offline workstation, copy the named weights and the approved encoder snapshot in advance. Build TensorRT plans on the target machine. Checkpoint hashes are checked at load time. [Download weights](https://github.com/dllu/demosaic/releases/tag/models-1) · [Checkpoint identities](current-model.md)

## Noise conditioning

Noise variance is modeled as `shot × signal + read` in black-subtracted, white-normalized sensor units. By default the command fits the coefficients on flat patches of the input. When the fit is unreliable, it uses a nominal model at the recorded ISO. The JSON beside the output records the method and both values. A flat scene with missing ISO metadata needs supplied coefficients or a matched profile.

```sh
.venv/bin/demosaic noise-profile calibration.raf camera-iso6400.json
.venv/bin/demosaic infer photo.raf photo.tiff --noise-profile camera-iso6400.json
```

Use a calibration exposure with smooth areas at several brightness levels from the same camera and ISO. The loader checks the fit and camera metadata. To supply a known calibration, pass both `--shot` and `--read`. For the Ochanomizu comparison the nominal ISO 6400 settings are `--shot 0.00128 --read 0.0000065536`.

## RAW and TIFF conventions

The main TIFF is unsigned 16-bit **linear camera RGB**. It can appear dark or green in an ordinary viewer. For viewing, request `--preview`, which applies camera white balance, the camera color matrix and the sRGB transfer curve. Both files honor camera orientation. The scale for highlight editing is in the linear TIFF description and JSON sidecar. Recover the linear value with `stored_code × linear_headroom / 65535`.

Use `--roi X Y WIDTH HEIGHT` for a native crop on the original, unrotated visible sensor grid. For a single-channel Bayer TIFF or NPY, supply the mosaic order and code range, for example `--pattern GRBG --black 64 --white 4095`. These arrays carry no camera metadata. The full research checkout also includes a DNG export helper. [DNG export and darktable editing](dng-export.md)

## Repeating mesh crops

[Ochanomizu comparison and settings](comparisons/README.md) · [Earlier experimental wire options and recipes](research-usage.md#repeating-mesh-crops)

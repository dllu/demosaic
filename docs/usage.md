# Restoring a photograph

Give `demosaic infer` an ordinary 2×2 Bayer RAW and a destination ending in `.tif` or `.tiff`. The default **Fast** mode uses CUDA and TensorRT. **Quality** uses PyTorch, with FP16 on CUDA or FP32 on CPU. Both produce one RGB pixel per visible sensor pixel. X-Trans and monochrome sensors are unsupported.

## Install

The lockfile targets Python 3.12+ and CUDA 13 on Linux. Install ExifTool (the `libimage-exiftool-perl` package on Debian/Ubuntu) for RAW camera and ISO metadata. For Fast, Quality or Spectral CA, request access to Meta's frozen feature encoder and authenticate with `hf auth login` after installation or set `HF_TOKEN`. [DINOv3 ConvNeXt-Small](https://huggingface.co/facebook/dinov3-convnext-small-pretrain-lvd1689m)

```sh
git clone --filter=blob:none --sparse https://github.com/dllu/demosaic.git
cd demosaic
git sparse-checkout set src third_party
uv sync --locked --extra fast
.venv/bin/demosaic infer photo.raf photo-linear.tiff --preview photo-srgb.tiff
.venv/bin/demosaic infer photo.raf photo-quality.tiff --mode quality
```

For Quality alone, use `uv sync --locked`. The sparse checkout skips the large research galleries. Use the current source checkout or a wheel built from it for Spectral CA, Direct CA and Unified. Source version 0.2.2 also includes the smooth-sky and clipped-light corrections. The original `models-1` wheel contains version 0.2.0. These Fast and Quality versions use the same published checkpoints. [Clipped-light comparison](comparisons/clipped-lights/README.md)

The first Fast or Quality export downloads the chosen restoration checkpoint and the pinned DINOv3 weights. Fast also builds tile engines for the local GPU. The first engine build and priming export took about 109 s on the GB10. Subsequent launches reuse the plans. Disk caches must be writable. [Cold and warm timings](native-corpus-budget.md)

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

## Calibrated lateral chromatic aberration

Direct CA predicts linear camera RGB directly from the Bayer mosaic. Each red and blue sample carries its own sensor-coordinate displacement. For camera RAWs it refines a smooth radial field from the full exposure, starting from the embedded nine-knot Fuji calibration when available. A bare mosaic array uses zero supplied displacement. Its weights are bundled. Install the CA extra and use the same sensor ROI and noise options as Quality.

```sh
uv sync --locked --extra ca
.venv/bin/demosaic infer photo.raf corrected.tiff --mode direct-ca
```

For repeating detail in a dark capture, run `.venv/bin/demosaic infer photo.raf restored.tiff --mode spectral-ca` with the same CA extra. It uses the Quality checkpoint and pinned DINOv3 encoder together with bundled optical and decoder weights. It estimates the red/blue displacement on the full frame, including when exporting a crop. [Cab mesh, independent gap and sky checks](comparisons/spectral-ca/README.md)

In a research checkout, pass `--spectral-checkpoint PATH` with `--mode spectral-ca` to run a compatible endpoint. Use `src/demosaic/weights/spectral-ca-boundary.safetensors` for the [boundary-aware model](comparisons/spectral-boundary/README.md). The TIFF sidecar records the checkpoint path and SHA256. For the experimental single-pass optics models, select `src/demosaic/weights/spectral-ca-optical.safetensors` or `src/demosaic/weights/spectral-ca-optical-joint.safetensors`. On a camera RAW, add `--calibrated-optics` to use the spatially validated radial/translation fit, supported embedded lens profiles, aperture-derived blur and transported saturation validity. Add `--anchor-dark-noise` to allow narrow dark-patch fits to scale the camera noise prior. The report gives the tested cameras and limitations. [Calibration, timings and native images](comparisons/ca-optical-inverse/README.md) With TensorRT 11 installed, `--spectral-engine-dir .cache/spectral-engines` compiles the photographic backbone for the current GPU and tile size on first use. Subsequent exports reuse its cache and report the number of tiles processed by each engine. [SNR, artifact controls and native comparisons](comparisons/spectral-support/README.md)

The earlier `--mode quality --joint-ca` reproduces the material-fit experiment. That fit flattens some shaded surfaces, including the plaque stars. [Direct CA comparison and scope](comparisons/direct-ca/README.md) · [Historical material-fit report](comparisons/celebration/README.md)

## Repeating mesh crops

[Ochanomizu comparison and settings](comparisons/README.md) · [Earlier experimental wire options and recipes](research-usage.md#repeating-mesh-crops)

## Standalone joint restoration

The research mode `unified` uses the 33.03M-parameter sensor-frame attention DRUNet trained for 64,000 updates. It uses the camera white balance, color matrix, calibrated CFA clipping thresholds and a noise-anchored signed GAT. A supported embedded lateral CA profile takes priority. For a RAW without one, the model fits one radial field across the visible sensor, including when you request a native crop. It also accepts an optional RGB blur sigma in sensor pixels.

```sh
.venv/bin/demosaic infer photo.raf restored.tiff --mode unified
.venv/bin/demosaic infer photo.raf blind-ca.tiff --mode unified --ca-prior blind
```

Use `--ca-prior refined` to measure the radial curves from the full Bayer exposure when the lens table may be incomplete. The fit also runs on full-frame bare mosaics and adds a calibration step to ROI exports. [Ground-truth tests, run times and native plaque comparison](comparisons/unified-frame/full-sensor-registration.md)

Use `--ca-prior embedded` to require source calibration, `--blur-sigma R G B` to supply known optical blur, or `--checkpoint PATH` to replay a compatible independent EMA endpoint. The export receipt records the model hash, noise conditioning and selected optical priors. [Training, native comparisons and limitations](comparisons/unified-frame/README.md) · [Matched spectrum checkpoint for explicit replay](comparisons/unified-frame/spectrum.md)

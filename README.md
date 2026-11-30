# demosaic

Joint Bayer demosaicing and denoising in linear camera RGB, with measured noise
conditioning, a DRUNet restoration trunk, frozen DINOv3 context and 16-bit output.

**For 100–102 MP on a GB10, use Native Corpus 100k EMA with `--native-100mp`.**
It keeps every Bayer sample. Nine real RAWs exported twice each in **8.06–8.81 s**
from fresh process launch through writing the linear TIFF, with cached engines and kernels.
On 32 matched photographic windows it scored **31.09 dB**, compared with **28.41 dB**
for binned fast Corpus. Brickwork, spokes and roofs survive better. Faint cab mesh and
low-contrast texture remain difficult. [Timing, exact targets and real cameras](docs/native-corpus-budget.md)

**For highest general quality, use the larger Corpus 100k EMA.** It leads the
nine-block native model on all 427 fixed photos, **37.247 versus 36.633 dB**.
It also retains more fine structure around the platform fence. For weak recurring wires
and mottled shading, its slower `--scene-detail` stage can help.
[Model choices and limitations](docs/current-model.md) · [PSNR history](docs/performance-history.md)

## Setup and inference

Linux, Python 3.12+, `uv` and a CUDA 13-compatible NVIDIA driver are required for
the lockfile. The frozen DINOv3 backbone needs approved Hugging Face access
through `HF_TOKEN` on first download. TensorRT 11 is required for the GB10 speed profile.

```bash
source scripts/env.sh
uv sync --extra dev --extra eval
uv pip install --python .venv/bin/python 'tensorrt-cu13==11.4.0.106'

OPENBLAS_NUM_THREADS=1 .venv/bin/demosaic infer \
  /mnt/external/demosaic/models/native-corpus-100k.safetensors photo.raf \
  /mnt/external/demosaic/output/photo-linear.tiff --native-100mp \
  --shot 0.00128 --read 0.0000065536 --tensorrt-cache .cache/native-corpus-100k/plans
```

The example noise coefficients are for the ISO6400 platform photo. Supply the input's
shot/read coefficients or a matched `--noise-profile`. The first 1472-pixel engine
build and small priming export took 108.5 s. A new local kernel build also took the
first full export to 10.26 s. The preset uses automatic TIFF headroom.
For highlight-critical photos, `--tile 1152 --overlap 64` gained 0.11 dB at +2 EV
on 18 independent photos and met the budget on all nine RAWs.
For recurring wire mesh, add `--mesh-carriers`. It can continue a strand across a real gap.
[Runtime setup and flags](docs/native-corpus-budget.md#run-it) · [Using noise profiles](docs/usage.md)

For the larger quality model, use its 512-pixel profile. A separate sRGB preview is optional.

```bash
.venv/bin/demosaic infer /mnt/external/demosaic/models/corpus-100k.pt photo.raf \
  /mnt/external/demosaic/output/photo-quality.tiff \
  --shot 0.00128 --read 0.0000065536 --tile 512 --overlap 64 --batch-size 4 \
  --precision float16 --fused-vst --linear-headroom auto
```

[Editing clipped highlights](docs/neutral-highlights.md) · [Known ADC-only inputs](docs/adc-detail.md) ·
[DNG and JPEG export](docs/dng-export.md) · [Hot pixels](docs/hot-pixel-clusters.md)

## Representative 100% crops

The two rows show Almaty rooftops and the Handorf façade at 160×160 native pixels.
Each uses the same synthetic noisy observation and exact target across methods. GRBG,
shot/read 0.00128/6.5536e−6, capture ×0.125 and display ×8. Native Corpus EMA
`8bc0a42fb0a27f6d7c629ab1d420404ac0ce41721a24418c80828c0c72507e8d`.
Local ROIs [286,295,160,160] and [299,314,160,160]. Sources by Nikolai Bulykin
and Friedrich Haag, CC BY-SA 4.0. [Sources, coordinates and render settings](docs/results/native-corpus-100k/step100000-grain1472/readme-gallery.json)

![Noisy, binned fast Corpus, Native Corpus 100k and exact targets for roofs and brickwork](docs/results/native-corpus-100k/step100000-grain1472/images/readme-native-photo-comparison.png)

The real GFX100S cab shows noisy Malvar, full Corpus 100k, full Corpus with scene
detail and the independent ISO100 AHD reference. DSCF3842, ROI [1026,6449,160,160],
shot/read 0.00128/6.5536e−6, RAW display ×16, full Corpus EMA
`87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`.
The ISO100 exposure has different aperture and motion. [Source and rendering](docs/scene-detail.md)

![Noisy cab, full Corpus, full Corpus scene detail and independent ISO100 AHD](docs/images/scene-detail-v2/cab-readme.png)

[Platform, foliage, sky and chain link](docs/gfx-qualitative.md) ·
[Fine green cab mesh](docs/gfx-green-mesh.md) · [Q2, Sony and GFX50R](docs/cross-camera-qualitative.md)

## Development

```bash
uv sync --extra dev --extra eval --extra nonlocal
uv run demosaic-experiment models
PYTHONPATH=.:src:scripts uv run pytest -q
```

[Architecture](docs/architecture.md) · [Experiment status and workflow](docs/experiments.md) ·
[Training pipeline](docs/training-pipeline.md) · [Native retraining and source coverage](docs/native-corpus-100k.md) ·
[All documentation](docs/index.md) · [Research diary](diary/index.md) · [Storage](docs/storage.md)

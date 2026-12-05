# Replaying the fixed qualitative comparisons

Use the same Bayer observations and native sensor coordinates for every model review. The [registry](../configs/fixed-qualitative.json) identifies each input and historical reference board by SHA256. It fixes the sensor rectangles, orientation, noise coefficients and display gain. All of the photographs, saved noise draws and capture siblings in this suite are held out of training.

| Scene | What to inspect | Reference and display |
| --- | --- | --- |
| Ochanomizu platform, DSCF3879 | Coarse chain link, foliage, building and overcast sky | Independent DSCF3880 ISO 100 AHD rendering. Nearby fitted noise profile, +2 EV. |
| Ochanomizu cab, DSCF3842 | Left and right fine green mesh at nominal ISO 6400 and the nearby profile | Independent DSCF3835 ISO 100 AHD and both camera JPEGs. RAW panels +4 EV. |
| Kentucky coffee-tree bark and raccoon fur | Fissures and individual hairs on the two frozen ISO 12800 RGGB observations | Exact synthetic RGB targets, 160×160 native at (48, 48), 0 EV. |
| Almaty rooftops and Handorf façade | Mortar, edges and small repeating structure within the original 102 MP synthetic sheet | Exact RGB targets. Frozen noise draw and full inference canvas, +3 EV. |
| Union Pacific celebration plaque, DSCF3689 | Stars, date, small shields, red/cyan rims and star shading, the wreath and six star transitions on visible-sensor row 3601 | Same-exposure Provia JPEG, independently registered. Full-frame fitted noise at ISO 250. RAW +2 EV. |
| Guangzhou IFC, DSCF5964 | Helipad rim, adjacent tower sky, a 96×96 halo, a shifted-grid control and four 512×512 open-sky regions | Same-exposure camera JPEG for the rim. Measured Bayer sites for the sky. Conditioning ISO 700, 1600 and 2500, +4 EV. |

[Plaque crops, star profiles and calibrated Quality](comparisons/celebration/README.md) include geometric controls using the same refined radial field, the embedded profile and an independent local measurement. Use `--mode direct-ca` for the standalone model, and `--mode quality --joint-ca` to reproduce the historical material fit. Use `--mode spectral-ca` for the jointly trained optical measurement path with the Quality backbone. [Released Spectral CA, signed cab contrast, plaque and sky](comparisons/spectral-ca/README.md) · [Four Spectral CA retrains](comparisons/spectral-support/README.md) · [Boundary model, native crops and texture-leakage tests](comparisons/spectral-boundary/README.md)

The direct review includes the date, letters, white rim, wreath and measured green samples inside the stars. [Direct CA review](comparisons/direct-ca/README.md)

The station ISO 100 photographs differ in aperture, exposure time and moving subjects. The IFC camera JPEG has its own tone curve and lens geometry. Only the simulated captures have exact targets. RawNIND and darktable crops in the README use matching native coordinates. The [IFC baselines](comparisons/ifc/README.md) use the fixed helipad and the central 256×256 pixels of the eastern sky region. [Station sources and processing](comparisons/fence-replay.md) · [Commons targets and credits](comparisons/README.md)

The two new optical checkpoints have standard and calibrated replays of all 37 regions. The comparison includes the stars and wreath, both Ochanomizu captures and all three IFC priors. [Single-pass optical models and native evidence](comparisons/ca-optical-inverse/README.md)

Both 64,000-update bottleneck models and the 13,000-update material branch have replays of all 37 registered cases. The reports include native plaque and mesh comparisons, IFC at all three noise settings and controls for pattern transfer outside the material. [Attention](comparisons/unified-frame/README.md#completed-a100-run) · [Green spectrum](comparisons/unified-frame/spectrum.md) · [Independent material states](comparisons/unified-frame/factorial.md#registered-native-crops)

The [standalone DRUNet-scale review](comparisons/unified-physics/README.md) also compares these 37 cases with Quality and Optical Joint, including the camera JPEG, star profiles and matched geometric correction on the plaque.

## Cache and replay

From a full research checkout, install the evaluation and inference dependencies with `uv sync --locked --extra fast --extra eval`. Configure the encoder as in the [inference guide](usage.md). The cache command verifies all source bytes, extracts each reference into an individual PNG and checks existing cached crops on repeat runs. It reads the existing local caches first. `--source-dir DIR` can point to a flat backup containing any missing inputs under their registered filenames. The personal full frames stay local. The synthetic sheet can also be rebuilt from the original 32 hash-bound prepared photos and recipes.

```sh
.venv/bin/python scripts/fixed_qualitative.py cache
.venv/bin/python scripts/fixed_qualitative.py render --mode fast --label review-fast
.venv/bin/python scripts/fixed_qualitative.py render --mode quality --label review-quality
```

The runner stores inputs under `.cache/fixed-qualitative/sources/`, fixed reference PNGs under `references/<registry SHA256>/`, and predictions under `runs/<label>/<scene>/<profile>/<region>/` within the same cache. Each result has native display pixels, floating-point camera RGB in sensor orientation, and a receipt binding inputs, checkpoint, inference settings, code and output hashes. IFC RGB panels rotate 90° counterclockwise for display. Each shifted-grid control drops 128 columns at the far sensor edge and restores the same physical pixels. The RAW panels use the same white balance, matrix, exposure and sRGB transfer function within a comparison. The +4 EV display for IFC is independent of the editor pipeline.

To rebuild the public comparison boards, use the labels of the two completed runs and a fresh output directory, then inspect the individual crops at 100%.

```sh
.venv/bin/python scripts/report_fixed_qualitative.py \
  --fast review-fast --quality review-quality \
  --output .cache/fixed-qualitative/public-boards
```

The report builds `ifc-methods.png`, `ifc-sky-texture.png` and `ifc-methods.json` from those two runs and the frozen external baselines. Refresh those three files in `docs/comparisons/ifc/` when the public modes change. The baseline rebuild is documented on the [IFC comparison page](comparisons/ifc/README.md).

For a new compatible training endpoint, render with `--checkpoint /path/to/endpoint` and the corresponding mode policy. Use a fresh label for every run and policy. For a component, evaluate the complete composed inference path and record its component identities. For lateral CA, render a third run with `--mode quality --joint-ca`, then use `scripts/report_ca_fixed.py --fast review-fast --quality review-quality --joint JOINT_LABEL --output NEW_DIRECTORY` to assemble all 37 native comparisons. Add `--direct DIRECT_LABEL` for the standalone model, `--spectral SPECTRAL_LABEL` for Spectral CA, and `--previous-spectral PARENT_LABEL` for its matched parent. To include historical IFC metrics and before-and-after boards in the training report, add `--previous-fast parent-fast --previous-quality parent-quality` to the report command and choose a fresh report directory. Link the comparison from the diary.

[Clipped-light replay against 0.2.1](comparisons/clipped-lights/README.md#fixed-set-replay) · [Smooth-sky boards and measurements](comparisons/smooth-sky/README.md) · [Bookkeeping after training](../AGENTS.md#bookkeeping-after-every-completed-training-run)

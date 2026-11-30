# Fast 102 MP Bayer export on the NVIDIA GB10

The [fully trained native 100k model](native-corpus-budget.md) gained 2.680 dB over this binned preset on the same photographic windows and exported all nine tested 100–102 MP RAWs in under nine seconds with cached plans.

`demosaic infer --fast-scene-detail` writes a full-resolution, camera-linear RGB16 TIFF. On three cached GFX100S RAFs, median times from process launch through file output were **8.23–8.53 seconds**. Nine of twelve individual exports finished under ten seconds. The regular 512-pixel scene-detail export took **44.94 seconds** on the cab. On an exact-target 102 MP photographic test, the binned profile gave up **3.50 dB**. The newer nine-block native model restores every Bayer site and improves on this speed preset. [Native retraining, timings and crops](native-corpus-100k.md) [Full timing receipts](results/fast-scene-102-v1/timing.json) · [Native building comparison](images/fast-scene-102-v1/sheet-1.png)

## Run on the GB10

Install the project and TensorRT 11 using the existing setup. Once the checkpoint, DINO weights and engines are cached, run the command below from the repository root. These noise coefficients are for the nominal GFX100S ISO6400 test. Supply the appropriate shot/read pair or a reliable noise profile for other inputs. [TensorRT installation and first-run costs](v120-tensorrt.md#run-it)

```bash
source scripts/env.sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/demosaic infer /mnt/external/demosaic/models/corpus-100k.pt photo.raf \
  /mnt/external/demosaic/output/photo-fast.tif \
  --fast-scene-detail --tensorrt-cache .cache/v120-trt-v1/plans \
  --shot .00128 --read .0000065536
```

On the measured workstation, `source .cache/v120-trt-v1/env.sh` exposes the existing TensorRT installation and sets the offline environment. Use it in place of the first two shell lines above.

The preset selects 1152-pixel FP16 TensorRT tiles, batch one, an FP16 encoder, adaptive DINO preview and fused variance stabilization. Physical reconstruction and blending use FP32. With an immutable, locally cached DINO revision and a matching engine, the loader defers the eager backbone weights. A plan build or eager fallback loads them on demand. The default overlap is 64. The TIFF uses unit linear headroom and contains 11,662 × 8,746 × 3 unsigned 16-bit samples on these cameras. A preview, extra highlight edits, or eight-view ensembling adds work. An ROI uses the whole frame to choose the same scales. Its purpose here is reproducibility, so exporting a tiny ROI still processes the frame.

## Timing and output checks

Each trial launched the installed CLI in a fresh process. The external wall timer includes Python, CUDA and model initialization, RAW decode, restoration, writing the 612 MB TIFF and JSON sidecar, and process exit. Inputs were local and the TensorRT plans were already compiled. The primary outputs went to the external USB SSD. Repeated exports of each source and noise setting reproduced the same full-file SHA256. The standalone nominal right-cab ROI matched all 76,800 codes in the full output.

| Measurements on 101.996 MP | Shot / read variance | Launch to exit, seconds | Median |
| --- | --- | --- | ---: |
| DSCF3842 cab, ISO6400 | 0.00128 / 6.5536e−6 | 12.44, 8.18, 8.25, 8.20 | 8.23 |
| DSCF3879 platform, ISO6400 | 0.00128 / 6.5536e−6 | 12.89, 8.22, 8.53, 8.19 | 8.38 |
| DSCF3880 platform, ISO100 | 2e−5 / 1.6e−9 nominal | 11.72, 8.50, 8.16, 8.56 | 8.53 |
| DSCF3842, native 1152 FP16 and adaptive DINO | Same ISO6400 setting | 14.90 | — |
| DSCF3842, native 512 FP16 and full scene detail | Same ISO6400 setting | 44.94 | — |

All three slow trials occurred in the first interleaved round, with longer checkpoint setup and restoration. TIFF writing took 0.42–0.45 s in that round. Across the remaining nine trials the shell measured 8.16–8.56 s. Timings can also vary with storage. Before deferring the unused eager DINO weights, nine runs took 9.26–9.79 s, but two later repeats spent over 2.6 s each writing the TIFF and exceeded 11 s. Building engines for the first time takes additional time. Five additional checks in the shared working tree, which had separate local CUDA kernel edits, reproduced the released TIFFs. They took 14.54 and 10.59 s on the platform, then 18.72, 10.46 and 8.31 s on the cab, platform and ISO100 frames. The slow cab spent 8.51 s in the first scale’s neural tile loop. Kernel changes and system load were not isolated in those checks.

For **multiple RAWs**, the batch script reuses one loaded model and follows each entry’s noise coefficients. Paths are relative to the directory running the command. An example manifest and invocation follow.

```json
[
  {"input":"cab.raf", "output":"output/cab.tif", "shot":0.00128, "read":0.0000065536},
  {"input":"daylight.raf", "output":"output/daylight.tif", "shot":0.00002, "read":0.0000000016}
]
```

```bash
.venv/bin/python scripts/fast_scene_batch.py /mnt/external/demosaic/models/corpus-100k.pt \
  jobs.json --tensorrt-cache .cache/v120-trt-v1/plans
```

The platform ISO6400, platform ISO100 and cab took **27.28 s total** with the batch script, or **9.09 s per photo** including launch and exit. Decode through sidecar write took 13.46, 5.89 and 5.79 s respectively. An independent run of the public Python calls took 21.84 s total, with corresponding per-image times of 8.73, 5.74 and 5.35 s. Each batch reproduced the single-file TIFFs byte for byte. [Batch exporter](../scripts/fast_scene_batch.py) · [Per-frame timing and hashes](results/fast-scene-102-v1/timing.json)

In a separate cab timing pilot, calibrating all 56 residual convolutions for FP8 gave 15.54 s. Keeping the learned trunk at FP16 and changing where it spends computation gave the larger saving. The 512-pixel quality control reproduced the full TIFF from the earlier scene-detail report byte for byte. [Frozen benchmark drivers, per-run sidecars and pilot receipts](results/fast-scene-102-v1/evidence.tar.xz) · [Full TIFF identities and duplicate storage](results/fast-scene-102-v1/storage.json) · [Earlier quality export](scene-detail.md#run-and-verify)

## Where the speed comes from

The same Corpus 100k EMA checkpoint powers each profile, SHA256 `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. The fast profile scores green-channel variation relative to sensor noise on a 512-pixel grid. It assigns the highest-detail regions native resolution, moderate-detail regions half resolution, and quieter regions quarter resolution. Binning preserves the four Bayer phases and optical sample centers. Each 2× reduction scales the local noise variance by 25/64.

Regions of the same scale share fixed-size network inputs. Inner margins exclude patch boundaries and native-coordinate tapers blend adjacent predictions. Each measured frame used 56 native, 126 half-scale and 232 quarter-scale regions, totaling 26 engine tiles. The ordinary native 1152 profile used 88 engine tiles. The fast output returns to the original Bayer measurements for smooth-field fits, windowed spectral shrinkage and local color correction. The process can retain faint repeated lines while also spreading structure across a real discontinuity. [Implementation](../src/demosaic/fast_scene.py)

## Exact native comparisons

We filled one 101.996 MP mosaic with 768-pixel canvases from 32 held-out Commons photographs, repeating them to fill the sensor and scoring one predetermined native crop per source. All canvases shared one camera transform and nominal ISO6400 noise at −3 EV, with display ×8. The frame-wide scale budget gave **28.41 dB** mean rendered PSNR against **31.91 dB** for full scene detail. Roof outlines soften, and false grid texture is visible around the brickwork and lettering. Exposure, ROI and display transform match across each row. [Full-sheet placement, sources, camera, noise seeds and paired scores](results/fast-scene-102-v1/sheet.json)

![Noisy timber-frame building, full scene detail, fast export and exact target](images/fast-scene-102-v1/sheet-1.png)

*Handorf Bäckerstraße 10 003 2021 06 20* by Friedrich Haag, CC BY-SA 4.0. Source canvas [250,78,768,768], crop [299,314,160,160], sheet crop [1067,314,160,160]. [Photograph](https://commons.wikimedia.org/wiki/File:Handorf_B%C3%A4ckerstra%C3%9Fe_10_003_2021_06_20.jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0/) · [Almaty roof on the full sheet](images/fast-scene-102-v1/sheet-0.png)

On the earlier 32-source confirmation panel, each 768 × 768 observation independently received its own scale allocation. The identical observations supply exact clean targets for the underexposed photos, sloped walls, clouds and gapped wire meshes. Scores use the inner 128 × 128 pixels of each 160 × 160 native crop. [Recipes, per-case metrics and earlier matched score identities](results/fast-scene-102-v1/photos.json)

| 32 cases per material | Plain Corpus | Full scene detail | Fast |
| --- | ---: | ---: | ---: |
| Underexposed photographs | 31.41 dB | 31.41 dB | 28.49 dB |
| Sloped wall | 59.55 dB | 66.73 dB | 63.93 dB |
| Gently varying clouds | 52.58 dB | 53.43 dB | 53.24 dB |
| Gapped mesh | 44.44 dB | 46.20 dB | 46.04 dB |

Fast recovered 27.80% of the true weak-wire contrast versus 27.04% for full scene detail and 0.56% for plain Corpus. In known gaps its mean weak-amplitude error rose to 3.35 linear 16-bit codes, compared with 2.17 and 0.19 respectively. The rail in the fast mesh crop also nearly disappears. [Native gapped mesh triplet](images/fast-scene-102-v1/mesh-0-triplet.png)

Both triplets below show noisy Malvar, fast Corpus, exact GT at native scale. Each uses GRBG, ROI [286,295,160,160] in a 768 × 768 canvas, shot/read 0.00128/6.5536e−6. The Almaty photo uses a source canvas starting at [246,88], display ×8. The analytic sloped wall uses fixture 96, display ×4. The small independent photo received a different resolution allocation from the same roof on the 102 MP sheet. *Алматы, парк 28 панфиловцев сверху (2)* by Nikolai Bulykin, CC BY-SA 4.0. [Photograph](https://commons.wikimedia.org/wiki/File:Алматы,_парк_28_панфиловцев_сверху_(2).jpg) · [License](https://creativecommons.org/licenses/by-sa/4.0/)

![Noisy Almaty roof, fast Corpus and exact GT](images/fast-scene-102-v1/photo-0-triplet.png)

![Noisy sloped wall, fast Corpus and exact GT](images/fast-scene-102-v1/wall-0-triplet.png)

## Standing GFX100S review

The sky stays smooth, and the building struts and coarse fence diamonds remain legible at display ×4. Leaf interiors merge and some fine building wires soften. Each board includes the noisy view, ordinary Corpus, full scene detail, fast Corpus, and the independently demosaiced DSCF3880 ISO100 exposure. [Sky](images/fast-scene-102-v1/main-overcast-sky.png) · [Building](images/fast-scene-102-v1/main-building-detail.png) · [Foliage](images/fast-scene-102-v1/main-foliage.png) · [Chain-link](images/fast-scene-102-v1/main-chain-link-fence.png)

At ×16 on the cab, both diagonal families appear on the right. The fast result suppresses the bright cyan speck on the left, but its background has a violet cast, the mesh looks overly regular, and long sections of rail fade under the nominal prior. The transferred prior retains more of the rail. Both camera JPEGs keep their original rendering. DSCF3835 ISO100 differs in aperture, exposure time and subject motion. Both GFX ISO100 frames are independent visual references. [Nominal left](images/fast-scene-102-v1/mesh-nominal-fine-green-mesh-left.png) · [Nominal right](images/fast-scene-102-v1/mesh-nominal-fine-green-mesh-right.png) · [Transferred left](images/fast-scene-102-v1/mesh-profile3879-fine-green-mesh-left.png) · [Transferred right](images/fast-scene-102-v1/mesh-profile3879-fine-green-mesh-right.png)

Both source RAFs, noise profiles, native ROIs, display exposures, baseline boards and independently registered reference coordinates are bound in the receipts and standing configurations. The study used zero training updates. The fixed 427-photo, known/unseen camera and Q2/Sony/GFX50R reviews retain their existing inference policies. [GFX provenance](results/fast-scene-102-v1/gfx.json) · [Review driver](../scripts/review_fast_scene.py) · [Performance history](performance-history.md)

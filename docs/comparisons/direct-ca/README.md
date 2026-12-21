# Direct CA from the Bayer mosaic

[Compare Direct CA with both Unified checkpoints](../unified-stage2/README.md#union-pacific) on the registered plaque. This report documents the original Direct CA model.

![Native plaque with geometric Quality, the previous material fit, the standalone model and the camera JPEG](plaque.png)

## The plaque at native resolution

The previous reconstruction erased measurable variation from all three stars. Direct CA preserves the gradual changes across their faces and the partial coverage at the tips. The raised date and small shields separate more clearly from the backing than in Quality with the same radial warp. Improvements in the gold letters are smaller. The wreath still looks soft and the smallest shield lettering is clearer in the camera JPEG.

DSCF3689 is a GFX100S ISO 250 RAF. The sensor crop is (8780, 3541, 475, 244). The original Provia JPEG crop is (8772, 3536, 475, 244). All raw reconstructions use the same as-shot color transform at +2 EV and all panels retain native pixels. The direct run fitted shot 0.000060672 and read 0 from the frame. The camera JPEG retains its own sharpening and tone curve. [Per-region crops](details.png) · [Full input, lens, noise, ROI and TIFF receipts](plaque.json)

![Date, main lettering, wreath and right shield from all four methods](details.png)

### What the raw green sites say about the stars

| Linear green, 10th to 90th percentile inside each star (DN16) | Left | Middle | Right |
| --- | ---: | ---: | ---: |
| Measured green photosites | 1,320 | 1,440 | 1,564 |
| Quality + geometric CA | 1,079 | 1,114 | 1,369 |
| Previous material fit | 0 | 0 | 0 |
| Direct CA | 1,167 | 1,455 | 1,434 |

The masks exclude the outer two pixels of the bright region and sample the same 77, 72 and 76 green photosites in every reconstruction. Sensor noise contributes to the observed spread. Neighboring, independently read green sites within each star also covary (correlations 0.42, 0.73 and 0.59). That supports genuine structure across the faces. The single exposure cannot identify the physical shape or lighting that produced it.

![Absolute green profiles with the observed green photosites overlaid on each reconstruction](star-shading.png)

On sensor row 3601, mean 10–90% transition width across the six edges and three channels is 4.19 pixels for geometric Quality, 3.22 for Direct CA and 1.25 for the material fit. The direct model narrows the geometric width by 23%. The largest local bright-side excursion on this row is 1.52% of the step and the largest dark-side excursion is 0.80%. Those measurements include texture, shading and noise. Independent high-pass registration on the full plaque leaves estimated red/green and blue/green offsets of 0.021 and 0.034 pixel for Direct CA, versus 0.117 and 0.054 for geometric Quality. The unnormalized RGB plot preserves the blue tint of the stars. [All three RGB traces](star-rgb.png) · [Widths, midpoint spreads and shoulder checks on five fixed rows](plaque.json)

### Detail outside the stars

Fine-band RMS measures local luminance contrast between Gaussian scales of 0.7 and 2.2 sensor pixels. Correlation tests whether the structure in that band also occurs in the independent camera rendering. One common registration was fitted using only low-frequency geometric Quality. Noise can raise RMS, and the JPEG has its own processing, so neither statistic alone measures recovered truth.

| Region | Direct CA contrast change vs geometric Quality | Correlation with JPEG, geometric Quality → Direct CA |
| --- | ---: | ---: |
| Date | +17.6% | 0.974 → 0.984 |
| Shields | +17.3% | 0.976 → 0.984 |
| White rim | +9.8% | 0.982 → 0.987 |
| Gold lettering | +8.5% | 0.966 → 0.978 |
| Wreath | +6.0% | 0.973 → 0.978 |

The old material fit still has slightly higher JPEG correlation on the gold lettering (0.980) and wreath (0.983). The strongest evidence of improvement on this real photo is the combination of recovered star shading, better channel registration and clearer date and shields. [Fixed masks, all three methods and per-region correlations](plaque.json)

## What the model learns

Direct CA is a three-scale convolutional network trained from random initialization. Its inputs are the original Bayer phases, the phases sampled at their calibrated subpixel positions, red and blue displacement maps, white balance and shot/read noise. The network returns every linear camera RGB pixel. The shared Bayer input code implements phase sampling. Its weights and RGB output are independent of Quality, DINOv3 and the earlier material-fitting policy.

Each training pass covers all 90,778 train-split Wikimedia Commons Quality Images plus 18,156 procedural scenes. Two independently generated banks provide different high-resolution source crops. Procedural sources include supersampled lines and shapes, shaded relief under varying illumination, weak texture, mesh and smooth fields. The sign, its camera JPEG, siblings, the two station scenes and the IFC tower remain outside training.

The forward model transports linear scene RGB into camera primaries under a sampled exposure. A normalized Gaussian point-spread function approximates optical blur in each color plane. Independent red and blue radial fields move the subpixel samples across a virtual sensor. Four quadrature samples integrate each detector pixel before Bayer sampling, Poisson shot noise, Gaussian read noise, black offset, saturation and 12/14/16-bit quantization. The supplied calibration has randomized errors and includes zero-CA cases. Lens, sensor position, camera response, noise and illumination change between visits.

The aligned target integrates the same projected scene over a finite pixel and retains an achromatic optical blur floor. Training penalizes radiance and spatial-derivative errors against these values. Thus a shaded or antialiased surface remains shaded or antialiased in the target. The QI canvases come from rendered photographs and retain processing from the source camera or editor. The procedural sources start from generated scene values. Three color planes and Gaussian optics approximate a physical lens. This capture supplies a radial CA table, while its actual point-spread functions and the relief of the sign are unknown.

Twelve passes produced 1,307,208 fresh observations and 40,860 AdamW updates. Training took 971.32 seconds on a local NVIDIA GB10, excluding source preparation and evaluation. The 978,620-parameter EMA endpoint has SHA256 `288d93c4792f3050c33792cde8278afae80e9efe2335e20fd1a33c17e2ab71f7`. A full 101,995,852-pixel linear TIFF took 28.18 seconds including decode, field fitting and writing, with other evaluation work running. The corresponding full-frame and separately exported plaque samples differ by 0.58 DN16 RMS after reversing each TIFF’s highlight scale.

## Optical tests with known targets

Each value is the mean linear-camera RGB PSNR in dB across independent test crops. In “Direct then geometric” the same trained network receives zero displacement, then its output is warped with the supplied calibration. The joint and deferred cases therefore use identical learned weights.

| Held-out panel | Quality | Quality + geometric | Direct, zero field | Direct then geometric | Direct CA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 photos, historical CA simulator | 31.23 | 32.07 | 32.86 | 33.10 | **34.21** |
| 128 fresh photos, training optics simulator | 34.55 | 35.53 | 37.81 | 37.90 | **39.57** |
| 48 procedural scenes, training optics simulator | 57.23 | **57.66** | 55.58 | 55.66 | 56.06 |

Direct CA improves over geometric Quality on 25/32 and 103/128 photos. On the historical 32, reversing the supplied field drops PSNR to 31.23 dB. The old composed material fit scored 32.55 dB on those identical observations. On the fresh 128, direct joint reconstruction also reduces mean spatial-derivative error from 892 to 782 DN16 relative to deferring the correction in the same network. The fresh photos are unseen images rendered by the training simulator, so the size of that gain need not carry to a new lens. On procedural scenes the joint field helps this network by 0.40 dB, yet geometric Quality wins on 32/48. [Source IDs, optical parameters, noise and per-image results](../../results/direct-ca-v1/optical.json) · [Earlier matched panel](../celebration/README.md#training-and-independent-evidence)

![Native flower crop with noisy CFA, geometric Quality, direct model and exact simulated target](../../results/direct-ca-v1/target-1.png)

![Native window crop with noisy CFA, geometric Quality, direct model and exact simulated target](../../results/direct-ca-v1/target-2.png)

Both boards use the same 96×96 sensor window at (16, 16), RGGB and 0 EV. Direct CA separates more of the seed texture in the flower and reduces colored leakage at the window frame. Fine roof texture remains weak. The first source crop is (197, 93, 308, 308), shot 5.3734e−5 and read 6.0262e−9. The second is (222, 90, 308, 308), shot 8.4652e−6 and read 5.2034e−10. Laitche released the flower photograph into the public domain. The window board adapts Stephan van Helden’s photograph by cropping, simulating capture and reconstructing, under CC BY-SA 4.0. [Venidium fastuosum – White](https://commons.wikimedia.org/wiki/File:Venidium_fastuosum_-_White.jpg) · [Ehemaliges Pfarrhaus](https://commons.wikimedia.org/wiki/File:D-6-74-163-119_Ehemaliges_Pfarrhaus.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## General denoising and standing scenes

The standard panels provide no lens displacement map. With zero supplied CA and IEEE FP32 inference, Direct CA scores **33.29 dB** on 427 photos × 7 conditions × 4 CFAs, **52.77 dB** on known cameras and **51.81 dB** on unseen cameras. The corresponding Quality scores are **37.25 / 54.34 / 53.98 dB**. Quality remains the stronger general denoiser. These camera numbers use measured CFA samples. [Canonical panel, counts and hashes](../../results/direct-ca-v1/primary.json) · [Per-observation scores](../../results/direct-ca-v1/primary-rows.jsonl.gz) · [PSNR history](../../performance-history.md)

- **Platform, DSCF3879/3880.** At +2 EV Direct CA retains the coarse diamond pattern but breaks wires against a mottled background. The overcast sky has colored patches. The bracket openings and leaf boundaries are cleaner in Quality. The ISO 100 f/5.6 frame provides an independent photographic reference. [Platform board](../../results/direct-ca-v1/platform.png)
- **Cab mesh, DSCF3842/3835.** On the left, Direct CA preserves the vertical rail and loses most intersecting wires. On the right the nominal ISO 6400 result replaces the mesh with broad colored patches. Transferred station noise conditioning brings back faint traces, still well behind Quality and the separate ISO 100 exposure. The board includes both camera JPEGs at their recorded rendering. [Both sides and both noise profiles at +4 EV](../../results/direct-ca-v1/cab.png)
- **Guangzhou IFC.** At +4 EV the outer helipad rim is faint at ISO 700 and fades further at 1600 and 2500. The as-shot JPEG and Quality at 700 separate more of its structure. Broad colored variations appear in the open sky and along the building edge, most evident at 700. Moving the tile grid changes the direct output by only 0.15, 0.13 and 0.12 DN16 RMS respectively. This stability does not remove the mottling. [ISO 700](../../results/direct-ca-v1/ifc-iso700.png) · [ISO 1600](../../results/direct-ca-v1/ifc-iso1600.png) · [ISO 2500](../../results/direct-ca-v1/ifc-iso2500.png)
- **Fixed exact targets.** Direct CA adds colored speckling on bark and around the Handorf façade and softens the Almaty roof ornaments. Fur and the adjoining branch preserve the large shapes but lose fine hairs. Direct CA / Quality native sRGB PSNR is 26.36 / 30.06 dB for bark, 32.75 / 33.94 for fur, 26.58 / 27.96 for Almaty and 23.97 / 27.58 for Handorf. [Native targets and reconstructions](../../results/direct-ca-v1/exact-targets.png)

The fixed release review contains 37 native cases, with sensor arrays and display panels under the local run label `direct-ca-v1-release`. These reviews cover the two GFX station scenes, DSCF3689, IFC and the four exact-target samples. The separate Q2/Sony/GFX50R gallery retains its previous checkpoint coverage. [Fixed review and reference hashes](../../results/direct-ca-v1/fixed.json) · [Render receipt](../../results/direct-ca-v1/fixed-run.json)

## How to reproduce

```sh
uv sync --locked --extra ca
.venv/bin/demosaic infer input.raf full.tiff --mode direct-ca
.venv/bin/demosaic infer input.raf plaque.tiff --mode direct-ca --roi 8780 3541 475 244
```

Direct CA uses its bundled EMA weights with CPU or CUDA. Camera RAWs use a frame-wide radial estimate, initialized from the supported Fuji table when present. The same field and absolute Bayer phase are used for crops and full-frame exports. Bare array inputs have zero supplied CA.

For training, prepare the two banks with `scripts/prepare_ca_scenes.py --bank 0 --output BANK0` and `--bank 1 --output BANK1`. Run `scripts/train_direct_ca.py --banks BANK0 BANK1 --output TRAIN --epochs 12`. Use `scripts/evaluate_direct_ca.py` for the fixed panels and held-out optical tests. The archive contains the exact training-source bytes. [Training receipt](../../results/direct-ca-v1/training.json) · [First bank](../../results/direct-ca-v1/bank0.json) · [Second bank](../../results/direct-ca-v1/bank1.json) · [Frozen training sources](../../results/direct-ca-v1/training-source.tar.xz)

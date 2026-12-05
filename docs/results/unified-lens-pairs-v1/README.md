# Can paired acquisitions teach blind CA to the existing Bayer encoder?

Only the calibrated model’s 248,455 lens parameters were fitted in this study. The ten changed tensors produce its red/blue displacement and RGB blur. The other 65 tensors are bitwise identical to the calibrated export. Each training scene was observed through two independently drawn radial lenses, with a common scene, exposure, sensor layout and PSF. Noise was drawn independently. The loss supervised field error in each exposure and the difference between the two. The GB10 trained for 4,000 updates on 80,000 observations in 85.3 seconds. The test uses EMA weights. [Recipe and training evidence](training.json) · [Frozen source](training-source.tar.gz) · [Calibration parent](../unified-physics-calibrated-v3/training.json)

| Held-out measure | Calibrated parent | Paired lens encoder |
|---|---:|---:|
| Blind red / blue displacement error, px | 0.771 / 0.863 | 0.769 / 0.864 |
| With calibration, red / blue error, px | 0.073 / 0.084 | 0.070 / 0.083 |
| Blind blur sigma MAE, px | 0.436 | 0.347 |
| 128 optically degraded photos with calibration, linear PSNR | 36.34 dB | 36.10 dB |

Predicting zero shift gives 0.766 / 0.861 px on the same 96 validation fields. Paired training improves blur estimation and gives little evidence of blind CA recovery. The full model’s 427-photo and known/unseen CFA scores belong to the parent. This scoped lens fit has its own optical panel, clipping measurements and native review. [All 96 fields and 126,273 clipped sites](lens-estimates.json) · [Photographic and procedural controls](optical.json)

The 37 fixed native regions and the Q2, Sony and GFX50R crops were rendered and inspected. Both nominal cab regions retain the parent’s contrast to about 0.1 percentage point. Painted metal acquires green and magenta mottling, and colored grain surrounds the IFC helipad. Faint swirls remain visible in its sky at all three noise settings. The plaque date and rim retain their definition. The photographic mesh reference was a separate ISO 100 exposure. [Cab and both camera JPEGs](cab.png) · [Directional contrast](cab-contrast.json) · [Platform and overcast sky](platform.png) · [IFC at 700](ifc-iso700.png) · [1600](ifc-iso1600.png) · [2500](ifc-iso2500.png) · [Plaque and JPEG](plaque.png) · [Three cameras](three-cameras.png) · [Fixed crop receipt](fixed-run.json)

The panels below are 96×96 native sensor pixels with a shared 0 EV display transform. Each compares the noisy Bayer observation, Quality with geometric correction, the paired-lens model and exact integrated RGB. [Noise, coordinates, sources and checkpoint hashes](triplets.json)

![Native sunflower detail](target-1.png)
![Native building windows](target-2.png)

Reproduce the composed checkpoint from the compact component and published calibrated model.

```bash
.venv/bin/python scripts/compose_unified_lens.py \
  src/demosaic/weights/unified-gat-calibrated.safetensors \
  docs/results/unified-lens-pairs-v1/lens.safetensors /tmp/unified-lens-pairs.safetensors
```

Its SHA256 is `d17cc46615a1b0353a5435dd8301caed947dd309af049297b5760f59b5347091`. The subsequent end-to-end geometry experiment starts with the full calibrated parent. [Full restoration studies](../../comparisons/unified-physics/README.md)

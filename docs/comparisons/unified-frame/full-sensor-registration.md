# Full-sensor chromatic registration before joint restoration

The optional `--ca-prior refined` estimates separate radial displacement curves for red and blue from the entire visible Bayer frame. The unified network receives the displacement at each detector position before it reconstructs RGB. On the Union Pacific plaque, the packaged 64k model gives a 2.44 px median star transition and 0.025 px RGB midpoint spread. Quality followed by fitted geometric correction gives 4.12 and 0.150 px. The newer 2k paired model has higher ordinary-photo PSNR and better cab texture, but its fitted plaque transition is still 3.98 px. [Model comparison](paired-optics.md) · [Registered profiles for the packaged model](../../results/unified-radial-registration/v7-stars.json) · [Paired model profiles](../../results/unified-radial-registration/paired-stars.json)

![Native DSCF3689 plaque, Quality, geometric correction, SOOC JPEG and three unified settings](../../results/unified-radial-registration/plaque-native.png)

The RAW panels use +2 EV at the same 475 × 244 unrotated sensor pixels, starting at (8780, 3541). The matched JPEG uses its registered camera rendering. The model preserves gradients across the stars and differences between the shaded edges of the lettering. On the six central star edges the packaged model has 0.51% maximum bright overshoot, 1.32% maximum undershoot and zero measured reversal. The date, wreath and fine shield lettering remain visibly softer in the 2k reconstruction. The historical fixed-geometry experiment used a different central extension of the Fuji table. The two replays have separate receipts. [Board provenance, exposure, conditioning and file hashes](../../results/unified-radial-registration/summary.json) · [Historical geometry control](paired-optics.md#full-frame-red-and-blue-registration)

## Known ground truth across held-out photographs

After an initial 30-source test, 80 additional disjoint Commons validation photographs supplied 448 × 448 Bayer exposures with known spatially varying optics. The forward model applies per-color optical blur and radial displacement on a twice-sampled latent image, integrates detector pixels, draws shot/read noise and quantizes the result. Each observation is restored with the same 2k EMA, noise and blur, using the original prior, the fit or the true field. PSNR is evaluated on four interior regions per photograph. Intervals resample whole photographs within each condition, with 16 independent sources per row. [Source hashes, Bayer phases, seed, optical coefficients and all scores](../../results/unified-radial-registration/synthetic-fields.json) · [Initial 30 sources](../../results/unified-radial-registration/development-fields.json)

| Supplied calibration | Gain from fitting, linear PSNR dB (95% interval) | Mean radial error before → after, px |
| --- | ---: | ---: |
| Both colors within 10% | +0.003 (−0.012, +0.021) | 0.043 → 0.068 |
| Missing blue | +1.292 (+0.621, +2.050) | 0.393 → 0.197 |
| Missing red | +0.422 (+0.269, +0.583) | 0.410 → 0.183 |
| Missing both colors | +2.093 (+1.494, +2.776) | 0.921 → 0.204 |
| Biased table on an ideal lens | +2.137 (+1.280, +3.034) | 0.799 → 0.244 |

The fit needs high-SNR structure shared with green. It can perturb an accurate prior and it can miss a shift on low-detail scenes. Each color uses up to 520 patches. A robust linear-plus-cubic function of radius pools the accepted subpixel offsets. Fewer than eight accepted patches for a color preserve its nominal curve. If neither curve has support, the usual embedded or blind policy applies. The CLI receipt records the actual selection and time. [Batched registration](../../../src/demosaic/radial_registration.py) · [Confirmed scores](../../results/unified-radial-registration/summary.json)

## Captures, negative controls and runtime

All seven GFX exposure/conditioning pairs reproduced the accepted patch counts from the original CPU implementation when given identical priors. Each color accepts a different set, including 219 red and 215 blue patches on the plaque. The packaged CLI's 16-bit plaque TIFF matched the registered replay to the last code. Its 31.23 s elapsed time included 11.12 s in lens calibration on a GB10 concurrently training and evaluating other models. These measurements include contention. [CPU and CUDA field parity](../../results/unified-radial-registration/fixed-field-equivalence.json) · [CLI export receipt](../../results/unified-radial-registration/plaque-v7-cli.json)

Both checkpoints completed the fixed 37-case replay. Compared with their embedded-prior outputs, the greatest display RMS differences were 3.71 levels on the plaque, 1.07 on the platform, 0.81 on the cab and 0.74 on IFC (8-bit display). The 2k model still shows dark diamonds within the larger fence cells. On the nominal cab it reaches 48/37% and 56/49% of the ISO 100 wire contrast in the two directions. The overcast sky stays even. The helipad rim and lower bracing are clearest at ISO 700, and the bracing fades at 1600 and 2500. Faint broad variation remains in the packaged model's dark sky. [Native differences and matched transforms](../../results/unified-radial-registration/native-differences.json) · [Packaged model fixed set](../../results/unified-radial-registration/v7-fixed.json) · [Paired model fixed set](../../results/unified-radial-registration/paired-fixed.json) · [Cab wires and independent references](../../results/unified-radial-registration/paired-cab.json)

```bash
.venv/bin/demosaic infer photo.raf corrected.tiff --mode unified --ca-prior refined
```

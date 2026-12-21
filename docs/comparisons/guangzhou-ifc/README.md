# Guangzhou IFC at night

This report documents version 0.2.0. [Fast and Quality in 0.2.1](../smooth-sky/README.md) · [Six-model IFC gallery through Unified Stage 2](../unified-stage2/README.md#guangzhou-ifc)

Fast loses the dim curved rim and braces of the rooftop helipad in DSCF5964. It also darkens the adjacent sky in patches. On this photograph, **Quality with a denoising ISO of 700** preserves much more of the rim and removes most of the darkening we measured. The camera exposed at ISO 2500. The lower number changes only the noise estimate used during reconstruction.

Daniel Lawrence Lu photographed the tower with a Fujifilm GFX100S and 55 mm lens at f/2.5, 1/42 s, on February 6, 2026. The camera JPEG shows the same exposure with Fuji’s Provia rendering and lens corrections. It gives a visual reference. The RAW supplies a separate check on the measured signal. [Source hashes, coordinates, weights, conditioning, display transforms and output hashes](measurements.json)

## Helipad

![Native helipad crops from the camera JPEG, noisy Bayer data, and both models with two noise estimates](helipad.png)

Each cell spans 256×256 original pixels. The portrait-oriented RAW crop starts at (3728, 1712). The matching camera JPEG crop starts at (3724, 1714), using an integer translation estimated from the surrounding lit windows. Five RAW panels share the as-shot white balance, camera matrix, +3.42 EV lift and sRGB display. The camera JPEG retains its own rendering. There is no clean ground truth for this exposure.

Under automatic conditioning Fast leaves a faint wedge below the lettering. Quality retains the inner curve and several braces. Lowering the estimate brings back part of the rim with Fast. Quality at 700 also separates the outer rail from the inner structure. The finest segments remain faint. Disabling Fast’s final grain and flat-field corrections alone leaves most of the original loss. [Measurements on the green Bayer samples at the rim](measurements.json)

## Sky beside the tower

![Same tower-edge sky at normal exposure and with a common narrow shadow display](tower-sky.png)

The first row uses the same +3.42 EV RGB display as the helipad. The second row magnifies the shadow differences. Each column samples the same measured green sites, applies the same three-pixel-sigma Gaussian average and displays normalized green levels 240 through 365 on a 0–65,535 scale. A dark patch extends to the right of the façade in automatic Fast. A horizontal edge cuts through the patch.

We searched the sky between 64 and 500 pixels outside the tower’s estimated silhouette for Fast’s strongest sustained darkening. The table uses the selected **96×96** patch at portrait origin **(5024, 5824)**. The RAW green samples there average **337.71** on the normalized 16-bit scale. The last column summarizes the wider search band.

| Reconstruction | Mean green in selected patch | Difference from measured green | 5th percentile green error across the band |
| --- | ---: | ---: | ---: |
| Fast, automatic | 303.36 | −10.17% | −6.45 |
| Fast, both final filters off | 303.45 | −10.14% | −21.64 |
| Fast weights, Quality’s 512-pixel tile policy, both filters off | 317.52 | −5.98% | −14.60 |
| Quality, automatic | 326.58 | −3.30% | −18.80 |
| Fast, denoising ISO 700 | 335.70 | −0.60% | −4.52 |
| Quality, denoising ISO 700 | 337.98 | +0.08% | −0.25 |

The sky means use restored green **at the physical green Bayer sites**. Each band measurement averages a 3×3 neighborhood of 32-pixel cells. The 5th percentile describes the darker tail of those overlapping neighborhoods. Some residual sky texture remains. Agreement of a patch mean measures a brightness error and cannot establish recovery of every pixel.

### Moving the tile grid

![The dark horizontal discontinuity shifts when the Fast tile grid is displaced by 128 pixels](tile-origin.png)

Removing 128 sensor columns at the distant left edge and restoring the same sky coordinates moved the horizontal edge by 128 pixels. The 16-pixel tile overlap moved from portrait rows 5822–5837 to 5694–5709. Both runs used the same checkpoint, noise coefficients and final filters. Both evaluated the contributing tiles with the same half-resolution DINO preview. The original-grid control reproduced the full-frame TIFF at every compared 16-bit channel value. This identifies a tile-dependent component of the halo. The filter controls also show that simply disabling Fast’s flat-field correction darkens more of the surrounding sky.

## Why 700 works here

Automatic inference found 2,468 usable flat patches, but they span too little brightness to establish separate shot and read terms across the exposure range. The released command falls back to its nominal coefficients for ISO 2500. At the patches’ median normalized intensity of 0.002755, the nominal model predicts variance 2.38×10⁻⁶. The measured variance is 4.88×10⁻⁷, about **4.9× lower**.

We fitted **one** parameter, the denoising ISO, to the sixteen intensity/variance bins from the RAW. We minimized mean squared log variance error using the existing noise law, with shot coefficient equal to 2×10⁻⁷ times ISO and read variance equal to (4×10⁻⁷ times ISO)². The fit gave 700.04. Repeating it on separate western and eastern sky regions gave 703.32 and 702.74. The JPEG and model outputs played no part in selecting 700. These measurements apply to this frame’s shadows. Bright highlights and other captures would need their own check.

## Reproducing the saved edit

The saved RawPuppy recipe includes a +3.42 EV lift, perspective correction and an AgX tone curve. These are 256×256 crops at (3416, 2712) in the resulting 8210×13665 export. The same recipe and output coordinates apply to all three panels.

![The actual edited helipad using Fast at 2500, Fast at 700 and Quality at 700](saved-edit.png)

With the original RAF and its RawPuppy sidecar together, this reproduces the Quality edit. To use Fast, select `--reconstruction fast` with the same denoising ISO.

```sh
rawpuppy export DSCF5964.raf guangzhou-quality.tif --reconstruction quality --denoise-iso 700
```

For a full-resolution linear camera RGB TIFF before perspective or tone edits, use the equivalent coefficients with the project command.

```sh
demosaic infer DSCF5964.raf guangzhou-linear.tif --mode quality --shot 0.00014 --read 7.84e-8
```

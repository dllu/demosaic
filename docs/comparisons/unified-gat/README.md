# First standalone signed-GAT study (2.5M parameters)

The 2.5M-parameter model and its DC-window experiments are historical. The [32.95M successor](../unified-physics/README.md) uses a native-resolution signed-GAT skip, teacher initialization and internal lens estimation.

This historical study predates the [DRUNet-scale restart](../unified-physics/README.md). Its Unified GAT learns camera-linear RGB from packed Bayer measurements. Every trainable parameter starts from random initialization. The network has 2,496,124 parameters and one learned RGB projection. A single encoder-decoder handles demosaicing, denoising and lateral chromatic aberration.

## Sensor coordinates and radiometry

The input retains the signed values of all four Bayer phases. With a supported embedded lens profile, a fixed interpolator also samples each phase at its calibrated red or blue displacement on the full visible detector grid. The original samples, interpolated samples, displacement planes, Bayer layout, noise coefficients, white balance and prior availability enter the same encoder. With a missing or withheld profile the network operates blind. Training drops the supplied field in a fraction of the optically displaced examples.

For linear signal \(x\), shot coefficient \(a\) and read variance \(b\), set \(c=b+3a^2/8\). Above the square-root endpoint the transform is the centered generalized Anscombe transform divided by its value at sensor white. Below the endpoint it uses the signed square root of \(ax+c\). The implementation rationalizes the difference of roots for precision and uses the identity in the shot-free, white-normalized limit. Negative measurements, camera white and highlight headroom all have distinct representations. The training target is the transform of clean radiance. Its inverse is algebraic. [Frozen source snapshot](../../results/unified-gat-v1/training-source.tar.xz)

Four convolutional resolutions have 40, 64, 96 and 128 channels. Gated residual blocks learn within each resolution. An 8×8 attention window at the coarsest resolution covers 128 sensor pixels per side. The last convolution predicts four RGB phases relative to an input color baseline. Pixel shuffle and the analytic inverse produce the output. The public inference graph runs once per tile and contains no post-backbone restoration network.

## Training and evaluation

The starting pool comprises 90,778 training-split QI photographs, 18,156 procedural sources per canvas bank and 4,096 measured patches drawn from 32 admitted RAW-pair training scenes. Simulated examples vary lens position, color displacement, blur, pixel integration, Poisson shot noise, Gaussian read noise and Bayer layout. The sharper optical target removes up to 0.45 pixel of the simulated Gaussian floor and retains finite detector integration. Other supervised examples include antialiased finite strands, interrupted crossings, confined colored perturbations, flat surfaces and smooth slopes. The registered train captures, plaque, helipad and their siblings stay outside training. [Archived trainer](../../results/unified-gat-v1/training-source.tar.xz) · [Measured-pair preparation](../../../scripts/prepare_unified_pairs.py) · [Colab subset preparation](../../../scripts/prepare_unified_cloud_bank.py)

The run began on the GB10. The first L4 assignment continued from 34,000 to 50,000 optimizer updates. It processed 464,000 examples at batch 32 and returned the raw parameters, optimizer moments and EMA. The GB10 then trained to update 70,000 using the full source banks. The second L4 received that state and started a 50,000-update continuation with lossless native patches from all 90,778 QI training photographs, larger optical canvases and the measured training pairs. All layers train in every segment. The same 32-example, 128-pixel training benchmark measured 1,012 examples/s on the GB10 and 1,190 on the first L4. [Cloud bank preparation](../../../scripts/prepare_unified_native_bank.py)

The second L4 recipe applies a radial optical warp to linear light before mosaicing and noise on finite strands, their matched blank controls, and a subset of native photographs. Paired interventions share the lens, exposure and read noise. This removes an association in the initial recipe between a supplied nonzero lens field and the material class. Native samples also contain independent sparse detector outliers. The output remains a single camera-linear RGB image.

## Matched training comparisons

Seven branches share the raw model, EMA and Adam state at update 34,000. Each received 4,000 further updates. The detail column measures the weaker of the eight aggregate cab contrast ratios across both native crops, two conditioning profiles and two strand directions. The ISO 100 reference has a different exposure and aperture. The flat statistic is green high-pass RMS in 16-bit sensor codes on independent smooth surfaces. A source-level SNR comparison uses independent exposures of 48 held-out photographs. [Checkpoint and timing bindings](../../results/unified-gat-v1/development.json) · [Numerical observations and fixed-set receipts](../../results/unified-gat-v1/development-receipts.json.gz)

| Training branch | Minimum cab contrast | Flat grain (DN16) | Calibrated optical PSNR (dB) | Mid-noise sRGB SNR difference from Quality (dB) |
|---|---:|---:|---:|---:|
| Original | 35.0% | 42.83 | 41.11 | -5.45 |
| Independent noise draws | 27.5% | 38.63 | 40.56 | -5.42 |
| Finite wires | 48.6% | 87.86 | 41.16 | -5.37 |
| Noise-normalized inputs | 46.9% | 82.09 | 41.05 | -5.38 |
| Matched controls | 36.0% | 30.81 | 41.01 | -5.43 |
| Wide color average | 36.1% | 24.53 | 40.47 | -6.38 |
| Photographic loss | 21.7% | 21.35 | 40.55 | -6.37 |

The finite-wire branch recovers more of the cab pattern and leaves colored specks on the train and texture in sky. Matched controls and photographic supervision reduce both grain and weak lines. Quality’s flat-field result on these draws is 3.74 DN16. Optical Joint retains both strand families more clearly at the protected train. The lettering and embossed star faces retain visible shading across the standalone branches. [Native comparison](../../results/unified-gat-v1/development.png)

![Registered native cab, overcast sky, IFC sky and plaque excerpts across Quality, Optical Joint and four matched standalone training branches](../../results/unified-gat-v1/development.png)

The 2.5M-parameter run was stopped at the request to restart at DRUNet scale. The scheduled 120,000-update endpoint was never produced. Its completed matched development studies are recorded above. [Stopped-run record](../../results/unified-gat-v1/interrupted.json) · [Frozen training sources](../../results/unified-gat-v1/training-source.tar.xz)

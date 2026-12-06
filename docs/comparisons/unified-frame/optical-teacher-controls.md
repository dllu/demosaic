# Camera training and optical teacher comparisons

Quality reaches 37.247 dB on 427 photos and 54.337 / 53.978 dB on the known and unseen measured-camera panels. All primary and repeat-noise scores below use blind single-view inference. The registered camera crops use the supplied lens metadata. [Standing panel definitions](../../performance-history.md) · [Matched 8k and 12k training controls](sensor-training-controls.md) · [Calibrated plaque and electronic response](optical-response.md#end-to-end-continuation-camera-averaging-and-the-calibrated-plaque)

| Endpoint | 427 photos | Known / unseen CFA | Six-repeat total SNR difference from Quality, low / middle / high |
| --- | --- | --- | --- |
| [PSF initialization 32k](../../results/psf-initialized-32000/checkpoint.json) | 37.278 | 54.276 / 53.725 | −0.171 / −0.235 / −0.231 |
| [Noise-projected convolution filters](../../results/covariance-transfer-96/checkpoint.json) | 37.267 | 54.267 / 53.950 | −0.229 / −0.260 / −0.248 |
| [Photographic texture with independent readouts](../../results/texture-transfer-768/checkpoint.json) | 37.243 | 54.229 / 53.869 | −0.239 / −0.278 / −0.267 |
| [Independent photographed texture](../../results/photographic-phase-1152/checkpoint.json) | 37.212 | 54.231 / 54.083 | −0.313 / −0.318 / −0.293 |
| [Circular pupil in the decoder](../../results/circular-pupil-576/checkpoint.json) | 37.268 | 54.295 / 53.893 | −0.198 / −0.253 / −0.247 |
| [Layerwise fitted decoder](../../results/stage-mixture-288/checkpoint.json) | 37.268 | 54.295 / 53.893 | −0.198 / −0.253 / −0.247 |
| [Matched material control](../../results/partition-control-384/checkpoint.json) | 37.253 | 54.319 / 53.941 | −0.258 / −0.274 / −0.257 |
| [Separate material supervision](../../results/partition-signed-384/checkpoint.json) | 37.256 | 54.287 / 53.962 | −0.245 / −0.264 / −0.251 |
| [Joint spatial and optical decoder](../../results/joint-spatial-optics-2500/checkpoint.json) | 37.207 | 54.340 / 53.916 | −0.391 / −0.303 / −0.263 |
| [Continuous noise 16k](../../results/continuous-long-16000/checkpoint.json) | 37.261 | 54.283 / 53.607 | −0.188 / −0.234 / −0.236 |
| [Projected teacher 12k](../../results/projected-teacher-12000/checkpoint.json) | 37.256 | 54.303 / 53.571 | −0.201 / −0.255 / −0.255 |
| [Measured PSF kernel 8k](../../results/measured-output-8000/checkpoint.json) | 37.243 | 54.342 / 53.606 | −0.206 / −0.247 / −0.225 |
| [PSF initialization 12k](../../results/psf-initialized-12000/checkpoint.json) | 37.255 | 54.300 / 53.786 | −0.179 / −0.242 / −0.236 |
| [Weight average](../../results/camera-fusion-16000/checkpoint.json) | 37.268 | 54.291 / 53.649 | −0.188 / −0.242 / −0.227 |
| [Transported read origin](../../results/fusion-origin-16000/checkpoint.json) | 37.268 | 54.346 / 53.898 | −0.188 / −0.242 / −0.229 |
| [PSF-conditioned decoder 16.8k](../../results/decoder-psf-16800/checkpoint.json) | 37.268 | 54.291 / 53.649 | −0.188 / −0.242 / −0.227 |
| [Spatial orientation output 16.48k](../../results/orientation-decoder-16480/checkpoint.json) | 37.268 | 54.345 / 53.897 | −0.188 / −0.242 / −0.230 |
| [Fitted repeat-aware RGB kernel](../../results/repeat-kernel-16000/checkpoint.json) | Pending | Pending | −0.199 / −0.252 / −0.249 |
| [Transported camera training 20k](../../results/physical-camera-20000/checkpoint.json) | 37.246 | 54.301 / 53.673 | −0.273 / −0.263 / −0.235 |
| [Transported camera training 24k](../../results/physical-camera-24000/checkpoint.json) | 37.249 | 54.289 / 53.733 | −0.265 / −0.268 / −0.252 |
| [Camera sources 28k](../../results/source-radiance-28000/checkpoint.json) | 37.271 | 54.248 / 53.434 | −0.193 / −0.243 / −0.234 |
| [Orientation teacher 12k](../../results/orientation-teacher-12000/checkpoint.json) | 37.254 | 54.300 / 53.585 | −0.202 / −0.258 / −0.257 |
| [Unified V7 teacher 12k](../../results/frame-teacher-12000/checkpoint.json) | 37.253 | 54.294 / 53.606 | −0.202 / −0.253 / −0.253 |
| [Joint PSF output 12k](../../results/measured-output-12000/checkpoint.json) | 37.253 | 54.294 / 53.546 | −0.186 / −0.244 / −0.244 |
| [Independent teacher exposure 12k](../../results/independent-teacher-12000/checkpoint.json) | 37.253 | 54.286 / 53.577 | −0.192 / −0.254 / −0.251 |
| [Proper radiance score 12k](../../results/radiance-mean-12000/checkpoint.json) | 37.252 | 54.293 / 53.591 | −0.186 / −0.249 / −0.249 |
| [Higher decoder rate 12k](../../results/decoder-rate-12000/checkpoint.json) | 37.202 | 54.300 / 53.799 | −0.355 / −0.309 / −0.283 |
| [Photographic contrast and read noise 12k](../../results/differential-photo-12000/checkpoint.json) | 37.254 | 54.307 / 53.619 | −0.224 / −0.259 / −0.242 |
| [Photographic contrast and read noise 16k](../../results/differential-photo-16000/checkpoint.json) | 37.254 | 54.283 / 53.657 | −0.208 / −0.242 / −0.231 |
| [Woven material 12k](../../results/woven-frame-12000/checkpoint.json) | 37.253 | 54.293 / 53.587 | −0.197 / −0.251 / −0.247 |
| [Woven material 16k](../../results/woven-frame-16000/checkpoint.json) | 37.258 | 54.256 / 53.661 | −0.199 / −0.245 / −0.251 |
| [Unified V7 teacher 24k](../../results/frame-teacher-24000/checkpoint.json) | 37.270 | 54.254 / 53.590 | −0.196 / −0.244 / −0.250 |

## Native detail and noise

The station/cab ISO 100 RAWs and independently processed JPEGs are photographic references. In the inspected continuations, the larger station fence has dark patches inside openings, and the weak diagonal in the cab fades under the horizontal bar. The overcast station sky stays smooth. The IFC helipad struts at +4 EV remain clearer at ISO 700 than at 2500. The two 16k models, projected-teacher and PSF-initialized models have faint low-frequency variation in the western ISO 700 sky. The weight average retains round dark fence openings. With the embedded lens profile its star tips and date remain softer than V7. Bark fissures, fur outlines and the Handorf beams persist, while the finer Almaty rooftop facets and brick joints merge. [Main station](../../gfx-qualitative.md) · [Cab reference exposures](../../gfx-green-mesh.md)

| Endpoint | Nominal left · right | Station fit, left · right | Star width / RGB spread, px | Bright overshoot |
| --- | --- | --- | --- | --- |
| [PSF initialization 32k](../../results/psf-initialized-32000/cab-contrast.json) | 33%/23% · 40%/38% | 37%/34% · 46%/42% | 3.76 / 0.67 | 0.51% |
| [Noise-projected convolution filters](../../results/covariance-transfer-96/cab-contrast.json) | 49%/28% · 58%/48% | 46%/35% · 55%/47% | 3.06 / 0.63 | 0.94% |
| [Photographic texture with independent readouts](../../results/texture-transfer-768/cab-contrast.json) | 48%/28% · 57%/47% | 46%/37% · 55%/47% | 3.06 / 0.59 | 1.39% |
| [Independent photographed texture](../../results/photographic-phase-1152/cab-contrast.json) | 48%/24% · 56%/42% | 43%/29% · 51%/40% | 3.27 / 0.57 | 1.00% |
| [Circular pupil in the decoder](../../results/circular-pupil-576/cab-contrast.json) | 50%/29% · 59%/50% | 47%/38% · 56%/49% | 3.07 / 0.63 | 0.84% |
| [Layerwise fitted decoder](../../results/stage-mixture-288/cab-contrast.json) | 50%/29% · 59%/50% | 47%/38% · 56%/49% | 3.27 / 0.61 | 0.40% |
| [Matched material control](../../results/partition-control-384/cab-contrast.json) | 50%/29% · 59%/50% | 47%/38% · 56%/49% | 3.29 / 0.62 | 0.31% |
| [Separate material supervision](../../results/partition-signed-384/cab-contrast.json) | 44%/25% · 52%/42% | 42%/34% · 50%/42% | 3.30 / 0.62 | 0.32% |
| [Joint spatial and optical decoder](../../results/joint-spatial-optics-2500/cab-contrast.json) | 43%/23% · 52%/42% | 41%/29% · 48%/42% | 3.33 / 0.61 | 0.08% |
| [Continuous noise 16k](../../results/continuous-long-16000/cab-contrast.json) | 37%/23% · 42%/40% | 35%/31% · 41%/40% | 3.83 / 0.64 | 0.64% |
| [Projected teacher 12k](../../results/projected-teacher-12000/cab-contrast.json) | 39%/25% · 44%/39% | 38%/32% · 45%/41% | 3.86 / 0.66 | 0.60% |
| [Measured PSF kernel 8k](../../results/measured-output-8000/cab-contrast.json) | 42%/27% · 46%/41% | 39%/31% · 44%/40% | 3.22 / 0.59 | 3.97% |
| [PSF initialization 12k](../../results/psf-initialized-12000/cab-contrast.json) | 39%/26% · 43%/41% | 40%/36% · 46%/44% | 3.81 / 0.68 | 0.58% |
| [Weight average](../../results/camera-fusion-16000/cab-contrast.json) | 37%/24% · 44%/41% | 36%/34% · 43%/42% | 3.83 / 0.66 | 0.54% |
| [Transported read origin](../../results/fusion-origin-16000/cab-contrast.json) | 37%/24% · 44%/42% | 36%/33% · 43%/42% | 3.83 / 0.66 | 0.51% |
| [PSF-conditioned decoder 16.8k](../../results/decoder-psf-16800/cab-contrast.json) | 37%/24% · 44%/41% | 36%/34% · 43%/42% | 3.30 / 0.63 | 0.30% |
| [Spatial orientation output 16.48k](../../results/orientation-decoder-16480/cab-contrast.json) | 48%/27% · 57%/47% | 45%/36% · 54%/46% | 3.83 / 0.66 | 0.51% |
| [Fitted repeat-aware RGB kernel](../../results/repeat-kernel-16000/cab-contrast.json) | 38%/24% · 45%/42% | 36%/33% · 43%/42% | 3.83 / 0.66 | 0.54% |
| [Transported camera training 20k](../../results/physical-camera-20000/cab-contrast.json) | 36%/24% · 43%/41% | 35%/30% · 44%/41% | 3.78 / 0.67 | 0.48% |
| [Transported camera training 24k](../../results/physical-camera-24000/cab-contrast.json) | 34%/24% · 41%/38% | 38%/34% · 57%/45% | 3.74 / 0.64 | 0.83% |
| [Camera sources 28k](../../results/source-radiance-28000/cab-contrast.json) | 36%/25% · 44%/42% | 36%/34% · 48%/42% | 3.74 / 0.65 | 0.63% |
| [Orientation teacher 12k](../../results/orientation-teacher-12000/cab-contrast.json) | 39%/25% · 44%/40% | 38%/33% · 45%/42% | 3.87 / 0.66 | 0.60% |
| [Unified V7 teacher 12k](../../results/frame-teacher-12000/cab-contrast.json) | 39%/25% · 44%/40% | 39%/33% · 45%/43% | 3.92 / 0.66 | 0.65% |
| [Joint PSF output 12k](../../results/measured-output-12000/cab-contrast.json) | 40%/25% · 45%/41% | 40%/33% · 47%/43% | 3.12 / 0.58 | 4.53% |
| [Independent teacher exposure 12k](../../results/independent-teacher-12000/cab-contrast.json) | 39%/25% · 44%/40% | 38%/33% · 45%/43% | 3.92 / 0.66 | 0.65% |
| [Proper radiance score 12k](../../results/radiance-mean-12000/cab-contrast.json) | 39%/25% · 44%/40% | 39%/33% · 45%/43% | 3.94 / 0.66 | 0.65% |
| [Higher decoder rate 12k](../../results/decoder-rate-12000/cab-contrast.json) | 37%/22% · 43%/40% | 38%/34% · 47%/47% | 3.85 / 0.66 | 0.46% |
| [Photographic contrast and read noise 12k](../../results/differential-photo-12000/cab-contrast.json) | 39%/25% · 44%/40% | 39%/34% · 45%/43% | 3.97 / 0.65 | 0.73% |
| [Photographic contrast and read noise 16k](../../results/differential-photo-16000/cab-contrast.json) | 36%/23% · 42%/39% | 35%/35% · 42%/43% | 3.90 / 0.64 | 0.68% |
| [Woven material 12k](../../results/woven-frame-12000/cab-contrast.json) | 39%/24% · 44%/40% | 41%/37% · 50%/47% | 3.91 / 0.67 | 0.62% |
| [Woven material 16k](../../results/woven-frame-16000/cab-contrast.json) | 37%/23% · 43%/40% | 37%/32% · 48%/41% | 3.82 / 0.64 | 0.89% |
| [Unified V7 teacher 24k](../../results/frame-teacher-24000/cab-contrast.json) | 35%/23% · 43%/40% | 36%/35% · 47%/42% | 3.78 / 0.64 | 0.72% |

The star statistics in this table use the fixed embedded lens profile. The independent full-sensor fit and diffraction-width experiment on DSCF3689 is reported separately. [Stars, text, shields and the matched camera JPEG](optical-response.md#calibrated-psf-response-at-supported-detector-sites)

## Noise-projected convolution filters

An analytic fit transfers the donor response to independent noise while penalizing change to genuine photographed texture. It uses 96 calibration acquisitions and zero neural optimizer updates. [Source and matched controls](photographic-transfer.md). Checkpoint SHA256 `b2bb77692fd24a9be39bc4cc4db6ea9b99985a1d3ad6c70d7af1c986fe34b119`. 0 reference-trajectory updates, 768 examples and 471.1 measured seconds. [Training data, weights, time and parent](../../results/covariance-transfer-96/training.json) · [Archive and source binding](../../results/covariance-transfer-96/checkpoint.json)

Photo PSNR differs from Quality by +0.020 dB (paired 95% interval +0.009 to +0.030). Relative to photographic-phase-1152, the three primary differences are +0.055 / +0.036 / −0.133 dB. [Quality and V7 comparisons](../../results/covariance-transfer-96/paired-primary.json) · [Matched photo and camera observations](../../results/covariance-transfer-96/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/covariance-transfer-96/fixed-run.json) · [Cab and JPEGs](../../results/covariance-transfer-96/cab.png) · [Foliage, sky and fence](../../results/covariance-transfer-96/platform.png) · [Plaque](../../results/covariance-transfer-96/plaque.png) · [IFC 700](../../results/covariance-transfer-96/ifc-iso700.png) · [1600](../../results/covariance-transfer-96/ifc-iso1600.png) · [2500](../../results/covariance-transfer-96/ifc-iso2500.png) · [Four exact targets](../../results/covariance-transfer-96/exact-targets.png) · [Other cameras](../../results/covariance-transfer-96/three-cameras.png) · [Six-repeat SNR](../../results/covariance-transfer-96/confirm-snr.json)

![Noise-projected convolution filters, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/covariance-transfer-96/fixed-triplet-1.png)

![Noise-projected convolution filters, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/covariance-transfer-96/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/covariance-transfer-96/fixed-triplets.json)

## Photographic texture with independent readouts

A merged rank-four update fits the encoder and decoder convolutions against independently measured complex bias and variance on photographic materials, registered camera images, flat fields and optical pairs. [Natural photographs, real cab and physical radiance](photographic-transfer.md). Checkpoint SHA256 `471867983d2814c89966f35560ffe29b30e4a12309f55f6302e070656c832303`. 768 reference-trajectory updates, 4,497 examples and 3,084.3 measured seconds. [Training data, weights, time and parent](../../results/texture-transfer-768/training.json) · [Archive and source binding](../../results/texture-transfer-768/checkpoint.json)

Photo PSNR differs from Quality by −0.005 dB (paired 95% interval −0.017 to +0.007). Relative to photographic-phase-1152, the three primary differences are +0.031 / −0.002 / −0.213 dB. [Quality and V7 comparisons](../../results/texture-transfer-768/paired-primary.json) · [Matched photo and camera observations](../../results/texture-transfer-768/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/texture-transfer-768/fixed-run.json) · [Cab and JPEGs](../../results/texture-transfer-768/cab.png) · [Foliage, sky and fence](../../results/texture-transfer-768/platform.png) · [Plaque](../../results/texture-transfer-768/plaque.png) · [IFC 700](../../results/texture-transfer-768/ifc-iso700.png) · [1600](../../results/texture-transfer-768/ifc-iso1600.png) · [2500](../../results/texture-transfer-768/ifc-iso2500.png) · [Four exact targets](../../results/texture-transfer-768/exact-targets.png) · [Other cameras](../../results/texture-transfer-768/three-cameras.png) · [Six-repeat SNR](../../results/texture-transfer-768/confirm-snr.json)

![Photographic texture with independent readouts, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/texture-transfer-768/fixed-triplet-1.png)

![Photographic texture with independent readouts, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/texture-transfer-768/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/texture-transfer-768/fixed-triplets.json)

## Independent photographed texture

Real photographic material under signed phase and independent-read supervision. [Numerical and native review](cfa-and-photographic-readouts.md). Checkpoint SHA256 `1d62dbf6fe178d2a8fdb32b9863a00b0f9a05023fff75e48c7c2a79b48f16b18`. 1,152 reference-trajectory updates, 6,758 examples and 2,092.6 measured seconds. [Training data, weights, time and parent](../../results/photographic-phase-1152/training.json) · [Archive and source binding](../../results/photographic-phase-1152/checkpoint.json)

Photo PSNR differs from Quality by −0.035 dB (paired 95% interval −0.048 to −0.023). Relative to partition-control-384, the three primary differences are −0.040 / −0.088 / +0.142 dB. [Quality and V7 comparisons](../../results/photographic-phase-1152/paired-primary.json) · [Matched photo and camera observations](../../results/photographic-phase-1152/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/photographic-phase-1152/fixed-run.json) · [Cab and JPEGs](../../results/photographic-phase-1152/cab.png) · [Foliage, sky and fence](../../results/photographic-phase-1152/platform.png) · [Plaque](../../results/photographic-phase-1152/plaque.png) · [IFC 700](../../results/photographic-phase-1152/ifc-iso700.png) · [1600](../../results/photographic-phase-1152/ifc-iso1600.png) · [2500](../../results/photographic-phase-1152/ifc-iso2500.png) · [Four exact targets](../../results/photographic-phase-1152/exact-targets.png) · [Other cameras](../../results/photographic-phase-1152/three-cameras.png) · [Six-repeat SNR](../../results/photographic-phase-1152/confirm-snr.json)

![Independent photographed texture, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/photographic-phase-1152/fixed-triplet-1.png)

![Independent photographed texture, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/photographic-phase-1152/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/photographic-phase-1152/fixed-triplets.json)

## Circular pupil in the decoder

A 576-update fit of existing decoder coefficients uses finite circular pupils and matched Gaussians. [Held-out photographic optics and real plaque](shared-decoder.md#training-the-decoder-on-circular-pupil-images). Checkpoint SHA256 `037b600b2847bffae3ef5df0df3bc12f2a4eb6b3d67ddc0a246b2f5873c6ba4b`. 576 reference-trajectory updates, 2,304 examples and 498.9 measured seconds. [Training data, weights, time and parent](../../results/circular-pupil-576/training.json) · [Archive and source binding](../../results/circular-pupil-576/checkpoint.json)

Photo PSNR differs from Quality by +0.020 dB (paired 95% interval +0.009 to +0.031). Relative to partition-control-384, the three primary differences are +0.015 / −0.024 / −0.048 dB. [Quality and V7 comparisons](../../results/circular-pupil-576/paired-primary.json) · [Matched photo and camera observations](../../results/circular-pupil-576/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/circular-pupil-576/fixed-run.json) · [Cab and JPEGs](../../results/circular-pupil-576/cab.png) · [Foliage, sky and fence](../../results/circular-pupil-576/platform.png) · [Plaque](../../results/circular-pupil-576/plaque.png) · [IFC 700](../../results/circular-pupil-576/ifc-iso700.png) · [1600](../../results/circular-pupil-576/ifc-iso1600.png) · [2500](../../results/circular-pupil-576/ifc-iso2500.png) · [Four exact targets](../../results/circular-pupil-576/exact-targets.png) · [Other cameras](../../results/circular-pupil-576/three-cameras.png) · [Six-repeat SNR](../../results/circular-pupil-576/confirm-snr.json)

![Circular pupil in the decoder, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/circular-pupil-576/fixed-triplet-1.png)

![Circular pupil in the decoder, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/circular-pupil-576/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/circular-pupil-576/fixed-triplets.json)

## Layerwise fitted decoder

One deployed decoder combines six immutable donors with 54 learned coefficients. The [training, exact crops and photographic response](shared-decoder.md) report includes its actual matched parent. Checkpoint SHA256 `d1ebd621b669537adba1f921311003abfb47d9fda6bc8537ffe0d940a7359673`. 288 reference-trajectory updates, 1,072 examples and 410.5 measured seconds. [Training data, weights, time and parent](../../results/stage-mixture-288/training.json) · [Archive and source binding](../../results/stage-mixture-288/checkpoint.json)

Photo PSNR differs from Quality by +0.020 dB (paired 95% interval +0.009 to +0.031). Relative to partition-control-384, the three primary differences are +0.015 / −0.024 / −0.048 dB. [Quality and V7 comparisons](../../results/stage-mixture-288/paired-primary.json) · [Matched photo and camera observations](../../results/stage-mixture-288/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/stage-mixture-288/fixed-run.json) · [Cab and JPEGs](../../results/stage-mixture-288/cab.png) · [Foliage, sky and fence](../../results/stage-mixture-288/platform.png) · [Plaque](../../results/stage-mixture-288/plaque.png) · [IFC 700](../../results/stage-mixture-288/ifc-iso700.png) · [1600](../../results/stage-mixture-288/ifc-iso1600.png) · [2500](../../results/stage-mixture-288/ifc-iso2500.png) · [Four exact targets](../../results/stage-mixture-288/exact-targets.png) · [Other cameras](../../results/stage-mixture-288/three-cameras.png) · [Six-repeat SNR](../../results/stage-mixture-288/confirm-snr.json)

![Layerwise fitted decoder, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/stage-mixture-288/fixed-triplet-1.png)

![Layerwise fitted decoder, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/stage-mixture-288/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/stage-mixture-288/fixed-triplets.json)

## Matched material control

A two-arm fit shares synthetic detector samples and a frozen 33M decoder. Both arms start from the same explicitly bound joint optical and directional initialization (301f7325…), which has a separate fixed material assessment. The orientation-only endpoint in this table is a related comparator. This control fits the six existing output rows on exact photos, optics, flats and finite woven materials. Both arms use one new optimizer each and the same 731.6-second job. Checkpoint SHA256 `b75b55479e1a1eab9d4d5b81ccd7389be60bcd34caca5ee9f1034f56da6b552f`. 384 reference-trajectory updates, 1,536 examples and 731.6 measured seconds. [Training data, weights, time and parent](../../results/partition-control-384/training.json) · [Archive and source binding](../../results/partition-control-384/checkpoint.json)

Photo PSNR differs from Quality by +0.005 dB (paired 95% interval −0.007 to +0.017). Relative to partition-signed-384, the three primary differences are −0.003 / +0.032 / −0.021 dB. [Quality and V7 comparisons](../../results/partition-control-384/paired-primary.json) · [Matched photo and camera observations](../../results/partition-control-384/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/partition-control-384/fixed-run.json) · [Cab and JPEGs](../../results/partition-control-384/cab.png) · [Foliage, sky and fence](../../results/partition-control-384/platform.png) · [Plaque](../../results/partition-control-384/plaque.png) · [IFC 700](../../results/partition-control-384/ifc-iso700.png) · [1600](../../results/partition-control-384/ifc-iso1600.png) · [2500](../../results/partition-control-384/ifc-iso2500.png) · [Four exact targets](../../results/partition-control-384/exact-targets.png) · [Tile stability](../../results/partition-control-384/grid.json) · [Other cameras](../../results/partition-control-384/three-cameras.png) · [Wire leakage](../../results/partition-control-384/crossing-leakage.json) · [Six-repeat SNR](../../results/partition-control-384/confirm-snr.json)

## Separate material supervision

The paired arm additionally penalizes a reversed residual response and separate measured and residual contributions past strand ends. See the [held-out and camera comparison](material-partition.md). Both arms share the same timed forward passes. Checkpoint SHA256 `9917af8c1057ef812802c06264b9885bf953fc738588ff0b3eee294da382c4b4`. 384 reference-trajectory updates, 1,536 examples and 731.6 measured seconds. [Training data, weights, time and parent](../../results/partition-signed-384/training.json) · [Archive and source binding](../../results/partition-signed-384/checkpoint.json)

Photo PSNR differs from Quality by +0.009 dB (paired 95% interval −0.003 to +0.020). Relative to partition-control-384, the three primary differences are +0.003 / −0.032 / +0.021 dB. [Quality and V7 comparisons](../../results/partition-signed-384/paired-primary.json) · [Matched photo and camera observations](../../results/partition-signed-384/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/partition-signed-384/fixed-run.json) · [Cab and JPEGs](../../results/partition-signed-384/cab.png) · [Foliage, sky and fence](../../results/partition-signed-384/platform.png) · [Plaque](../../results/partition-signed-384/plaque.png) · [IFC 700](../../results/partition-signed-384/ifc-iso700.png) · [1600](../../results/partition-signed-384/ifc-iso1600.png) · [2500](../../results/partition-signed-384/ifc-iso2500.png) · [Four exact targets](../../results/partition-signed-384/exact-targets.png) · [Other cameras](../../results/partition-signed-384/three-cameras.png) · [Wire leakage](../../results/partition-signed-384/crossing-leakage.json) · [Six-repeat SNR](../../results/partition-signed-384/confirm-snr.json)

## Joint spatial and optical decoder

All decoder, optics, directional and sensor weights train together from the combined 33M checkpoint on QI photos, registered cameras, optical pairs and finite materials. Checkpoint SHA256 `16b311b90d1eeaf00a5a8dbde333d8a1593fb186ffe6465c4e02e50231614138`. 2,500 reference-trajectory updates, 20,000 examples and 3,767.0 measured seconds. [Training data, weights, time and parent](../../results/joint-spatial-optics-2500/training.json) · [Archive and source binding](../../results/joint-spatial-optics-2500/checkpoint.json)

Photo PSNR differs from Quality by −0.041 dB (paired 95% interval −0.055 to −0.027). Relative to fusion-origin-16000, the three primary differences are −0.061 / −0.005 / +0.018 dB. [Quality and V7 comparisons](../../results/joint-spatial-optics-2500/paired-primary.json) · [Matched photo and camera observations](../../results/joint-spatial-optics-2500/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/joint-spatial-optics-2500/fixed-run.json) · [Cab and JPEGs](../../results/joint-spatial-optics-2500/cab.png) · [Foliage, sky and fence](../../results/joint-spatial-optics-2500/platform.png) · [Plaque](../../results/joint-spatial-optics-2500/plaque.png) · [IFC 700](../../results/joint-spatial-optics-2500/ifc-iso700.png) · [1600](../../results/joint-spatial-optics-2500/ifc-iso1600.png) · [2500](../../results/joint-spatial-optics-2500/ifc-iso2500.png) · [Four exact targets](../../results/joint-spatial-optics-2500/exact-targets.png) · [Other cameras](../../results/joint-spatial-optics-2500/three-cameras.png) · [Six-repeat SNR](../../results/joint-spatial-optics-2500/confirm-snr.json)

![Joint spatial and optical decoder, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/joint-spatial-optics-2500/fixed-triplet-1.png)

![Joint spatial and optical decoder, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/joint-spatial-optics-2500/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/joint-spatial-optics-2500/fixed-triplets.json)

## Continuous noise 16k

Continuation of the continuous sensor-noise mixture. Checkpoint SHA256 `4e8bf432ac93faab0efd9582cea3a98a79e90888ba096343c083fcc670127d48`. 16,000 reference-trajectory updates, 128,000 examples and 18,490.0 measured seconds. [Training data, weights, time and parent](../../results/continuous-long-16000/training.json) · [Archive and source binding](../../results/continuous-long-16000/checkpoint.json)

Photo PSNR differs from Quality by +0.013 dB (paired 95% interval +0.001 to +0.025). Relative to continuous-long-12000, the three primary differences are +0.005 / −0.031 / +0.000 dB. [Quality and V7 comparisons](../../results/continuous-long-16000/paired-primary.json) · [Matched photo and camera observations](../../results/continuous-long-16000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/continuous-long-16000/fixed-run.json) · [Cab and JPEGs](../../results/continuous-long-16000/cab.png) · [Foliage, sky and fence](../../results/continuous-long-16000/platform.png) · [Plaque](../../results/continuous-long-16000/plaque.png) · [IFC 700](../../results/continuous-long-16000/ifc-iso700.png) · [1600](../../results/continuous-long-16000/ifc-iso1600.png) · [2500](../../results/continuous-long-16000/ifc-iso2500.png) · [Four exact targets](../../results/continuous-long-16000/exact-targets.png) · [Tile stability](../../results/continuous-long-16000/grid.json) · [Other cameras](../../results/continuous-long-16000/three-cameras.png) · [Wire leakage](../../results/continuous-long-16000/crossing-leakage.json) · [Six-repeat SNR](../../results/continuous-long-16000/confirm-snr.json) · [Exact crop provenance](../../results/continuous-long-16000/triplets.json)

![Continuous noise 16k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/continuous-long-16000/target-1.png)

![Continuous noise 16k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/continuous-long-16000/target-2.png)

## Projected teacher 12k

Teacher corrections to block mean and fine detail contribute in proportion to their measured agreement with the training target. Checkpoint SHA256 `88e805aa34378634c87e7636a215b909888e6da1d30ca1071a4f8b5c0382e9c4`. 12,000 reference-trajectory updates, 96,000 examples and 13,529.7 measured seconds. [Training data, weights, time and parent](../../results/projected-teacher-12000/training.json) · [Archive and source binding](../../results/projected-teacher-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.009 dB (paired 95% interval −0.001 to +0.019). Relative to continuous-long-12000, the three primary differences are +0.000 / −0.011 / −0.035 dB. [Quality and V7 comparisons](../../results/projected-teacher-12000/paired-primary.json) · [Matched photo and camera observations](../../results/projected-teacher-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/projected-teacher-12000/fixed-run.json) · [Cab and JPEGs](../../results/projected-teacher-12000/cab.png) · [Foliage, sky and fence](../../results/projected-teacher-12000/platform.png) · [Plaque](../../results/projected-teacher-12000/plaque.png) · [IFC 700](../../results/projected-teacher-12000/ifc-iso700.png) · [1600](../../results/projected-teacher-12000/ifc-iso1600.png) · [2500](../../results/projected-teacher-12000/ifc-iso2500.png) · [Four exact targets](../../results/projected-teacher-12000/exact-targets.png) · [Tile stability](../../results/projected-teacher-12000/grid.json) · [Sky transfer](../../results/projected-teacher-12000/real-sky-transfer.json) · [Other cameras](../../results/projected-teacher-12000/three-cameras.png) · [Wire leakage](../../results/projected-teacher-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/projected-teacher-12000/confirm-snr.json) · [Exact crop provenance](../../results/projected-teacher-12000/triplets.json)

![Projected teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/projected-teacher-12000/target-1.png)

![Projected teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/projected-teacher-12000/target-2.png)

## Measured PSF kernel 8k

A 384-coefficient calibrated PSF kernel shares the existing RGB output convolution. It uses the parent path for blind inference. Checkpoint SHA256 `c53680631f6a90b24ba45ad734e6cba67019d5bd2d872012b84d17d25edd4bc1`. 8,000 reference-trajectory updates, 64,384 examples and 8,223.1 measured seconds. [Training data, weights, time and parent](../../results/measured-output-8000/training.json) · [Archive and source binding](../../results/measured-output-8000/checkpoint.json)

The totals include 384 coefficient-fit samples and 284.74 seconds on an A100 after the 8k neural EMA. The independent calibrated-blur test gains 0.629 dB on sharp targets. [Native examples and timing](optical-response.md#calibrated-psf-response-at-supported-detector-sites)

Photo PSNR differs from Quality by −0.004 dB (paired 95% interval −0.012 to +0.004). Relative to continuous-sensor-8000, the three primary differences are +0.000 / +0.000 / +0.000 dB. [Quality and V7 comparisons](../../results/measured-output-8000/paired-primary.json) · [Matched photo and camera observations](../../results/measured-output-8000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/measured-output-8000/fixed-run.json) · [Cab and JPEGs](../../results/measured-output-8000/cab.png) · [Foliage, sky and fence](../../results/measured-output-8000/platform.png) · [Plaque](../../results/measured-output-8000/plaque.png) · [IFC 700](../../results/measured-output-8000/ifc-iso700.png) · [1600](../../results/measured-output-8000/ifc-iso1600.png) · [2500](../../results/measured-output-8000/ifc-iso2500.png) · [Four exact targets](../../results/measured-output-8000/exact-targets.png) · [Tile stability](../../results/measured-output-8000/grid.json) · [Other cameras](../../results/measured-output-8000/three-cameras.png) · [Wire leakage](../../results/measured-output-8000/crossing-leakage.json) · [Six-repeat SNR](../../results/measured-output-8000/confirm-snr.json) · [Exact crop provenance](../../results/measured-output-8000/triplets.json)

![Measured PSF kernel 8k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/measured-output-8000/target-1.png)

![Measured PSF kernel 8k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/measured-output-8000/target-2.png)

## PSF initialization 12k

The encoder optics channels start at the fitted PSF calibration and participate in subsequent end-to-end training. Checkpoint SHA256 `13eaf59c747ea932dc2ed98e47c746f1f89369a63c06e61695ed78e2079299a7`. 12,000 reference-trajectory updates, 96,000 examples and 13,491.1 measured seconds. [Training data, weights, time and parent](../../results/psf-initialized-12000/training.json) · [Archive and source binding](../../results/psf-initialized-12000/checkpoint.json)

The independent PSF initialization used 800 additional calibration updates on 3,200 examples. Its measured time is itemized in the training receipt.

Photo PSNR differs from Quality by +0.008 dB (paired 95% interval −0.002 to +0.018). Relative to identifiable-psf-12000, the three primary differences are +0.000 / −0.001 / +0.198 dB. [Quality and V7 comparisons](../../results/psf-initialized-12000/paired-primary.json) · [Matched photo and camera observations](../../results/psf-initialized-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/psf-initialized-12000/fixed-run.json) · [Cab and JPEGs](../../results/psf-initialized-12000/cab.png) · [Foliage, sky and fence](../../results/psf-initialized-12000/platform.png) · [Plaque](../../results/psf-initialized-12000/plaque.png) · [IFC 700](../../results/psf-initialized-12000/ifc-iso700.png) · [1600](../../results/psf-initialized-12000/ifc-iso1600.png) · [2500](../../results/psf-initialized-12000/ifc-iso2500.png) · [Four exact targets](../../results/psf-initialized-12000/exact-targets.png) · [Other cameras](../../results/psf-initialized-12000/three-cameras.png) · [Wire leakage](../../results/psf-initialized-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/psf-initialized-12000/confirm-snr.json) · [Exact crop provenance](../../results/psf-initialized-12000/triplets.json)

![PSF initialization 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/psf-initialized-12000/target-1.png)

![PSF initialization 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/psf-initialized-12000/target-2.png)

## Weight average

One decoder uses a convex average of four related EMA weight sets. The coefficients were fitted on registered camera data and training photographs. Checkpoint SHA256 `1c3e34e51bc1526d6339d07867baa8dfd12574d89b22de9bc5c378f136fa79a8`. 16,000 reference-trajectory updates, 128,520 examples and 18,654.8 measured seconds. [Training data, weights, time and parent](../../results/camera-fusion-16000/training.json) · [Archive and source binding](../../results/camera-fusion-16000/checkpoint.json)

The reference trajectory is the continuous 16k parent. The time includes a further 164.83 seconds to fit the combination. Individual parent histories overlap. The camera-source 20k, continuous 16k, projected-teacher 12k and identifiable-PSF 12k weights contribute 57.13%, 32.43%, approximately zero and 10.44%. [Full constituent identity and cost](../../results/camera-fusion-16000/training.json) · [Fresh-draw comparisons](../../results/camera-fusion-16000/fusion-study.json)

Photo PSNR differs from Quality by +0.021 dB (paired 95% interval +0.010 to +0.032). Relative to source-radiance-16000, the three primary differences are +0.009 / −0.026 / +0.109 dB. [Quality and V7 comparisons](../../results/camera-fusion-16000/paired-primary.json) · [Matched photo and camera observations](../../results/camera-fusion-16000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/camera-fusion-16000/fixed-run.json) · [Cab and JPEGs](../../results/camera-fusion-16000/cab.png) · [Foliage, sky and fence](../../results/camera-fusion-16000/platform.png) · [Plaque](../../results/camera-fusion-16000/plaque.png) · [IFC 700](../../results/camera-fusion-16000/ifc-iso700.png) · [1600](../../results/camera-fusion-16000/ifc-iso1600.png) · [2500](../../results/camera-fusion-16000/ifc-iso2500.png) · [Four exact targets](../../results/camera-fusion-16000/exact-targets.png) · [Other cameras](../../results/camera-fusion-16000/three-cameras.png) · [Wire leakage](../../results/camera-fusion-16000/crossing-leakage.json) · [Six-repeat SNR](../../results/camera-fusion-16000/confirm-snr.json) · [Exact crop provenance](../../results/camera-fusion-16000/triplets.json)

![Weight average, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/camera-fusion-16000/target-1.png)

![Weight average, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/camera-fusion-16000/target-2.png)

## Transported read origin

The same learned weights use the noise-calibrated GAT origin. The 16k trajectory and fit time are shared with the parent. This inference policy uses zero further training updates. Checkpoint SHA256 `84e15778e8aa8188fcb79921d60fe05c137b323d6a0299ef7c46594cbf56dfd8`. 16,000 reference-trajectory updates, 128,520 examples and 18,654.8 measured seconds. [Training data, weights, time and parent](../../results/fusion-origin-16000/training.json) · [Archive and source binding](../../results/fusion-origin-16000/checkpoint.json)

Photo PSNR differs from Quality by +0.020 dB (paired 95% interval +0.009 to +0.031). Relative to camera-fusion-16000, the three primary differences are −0.000 / +0.055 / +0.249 dB. [Quality and V7 comparisons](../../results/fusion-origin-16000/paired-primary.json) · [Matched photo and camera observations](../../results/fusion-origin-16000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/fusion-origin-16000/fixed-run.json) · [Cab and JPEGs](../../results/fusion-origin-16000/cab.png) · [Foliage, sky and fence](../../results/fusion-origin-16000/platform.png) · [Plaque](../../results/fusion-origin-16000/plaque.png) · [IFC 700](../../results/fusion-origin-16000/ifc-iso700.png) · [1600](../../results/fusion-origin-16000/ifc-iso1600.png) · [2500](../../results/fusion-origin-16000/ifc-iso2500.png) · [Four exact targets](../../results/fusion-origin-16000/exact-targets.png) · [Other cameras](../../results/fusion-origin-16000/three-cameras.png) · [Wire leakage](../../results/fusion-origin-16000/crossing-leakage.json) · [Six-repeat SNR](../../results/fusion-origin-16000/confirm-snr.json) · [Exact crop provenance](../../results/fusion-origin-16000/triplets.json)

![Transported read origin, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/fusion-origin-16000/target-1.png)

![Transported read origin, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/fusion-origin-16000/target-2.png)

## PSF-conditioned decoder 16.8k

An 800-update calibration fits 2,304 coefficients inside eight existing decoder activations on optically paired ordinary photos and flats. Its parent is the 16k weight average. Checkpoint SHA256 `d5e32fab70a66747eae149b57c4e644ea2cd65b11c12cc0fa9b4284084ed3e6f`. 16,800 reference-trajectory updates, 131,720 examples and 18,999.0 measured seconds. [Training data, weights, time and parent](../../results/decoder-psf-16800/training.json) · [Archive and source binding](../../results/decoder-psf-16800/checkpoint.json)

Photo PSNR differs from Quality by +0.021 dB (paired 95% interval +0.010 to +0.032). Relative to measured-output-12000, the three primary differences are +0.015 / −0.004 / +0.103 dB. [Quality and V7 comparisons](../../results/decoder-psf-16800/paired-primary.json) · [Matched photo and camera observations](../../results/decoder-psf-16800/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/decoder-psf-16800/fixed-run.json) · [Cab and JPEGs](../../results/decoder-psf-16800/cab.png) · [Foliage, sky and fence](../../results/decoder-psf-16800/platform.png) · [Plaque](../../results/decoder-psf-16800/plaque.png) · [IFC 700](../../results/decoder-psf-16800/ifc-iso700.png) · [1600](../../results/decoder-psf-16800/ifc-iso1600.png) · [2500](../../results/decoder-psf-16800/ifc-iso2500.png) · [Four exact targets](../../results/decoder-psf-16800/exact-targets.png) · [Tile stability](../../results/decoder-psf-16800/grid.json) · [Other cameras](../../results/decoder-psf-16800/three-cameras.png) · [Wire leakage](../../results/decoder-psf-16800/crossing-leakage.json) · [Six-repeat SNR](../../results/decoder-psf-16800/confirm-snr.json) · [Exact crop provenance](../../results/decoder-psf-16800/triplets.json)

![PSF-conditioned decoder 16.8k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/decoder-psf-16800/target-1.png)

![PSF-conditioned decoder 16.8k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/decoder-psf-16800/target-2.png)

## Spatial orientation output 16.48k

Three gains share the existing RGB output convolution and modulate the three measured angular bands. The calibrated parent has 1,728 additional directional weights trained for 480 updates. Checkpoint SHA256 `a3a317c975a08d704d1f1beb76e5f26faff9e00c47cc447938b203a1ee0599f4`. 16,480 reference-trajectory updates, 130,440 examples and 18,955.7 measured seconds. [Training data, weights, time and parent](../../results/orientation-decoder-16480/training.json) · [Archive and source binding](../../results/orientation-decoder-16480/checkpoint.json)

Photo PSNR differs from Quality by +0.020 dB (paired 95% interval +0.009 to +0.031). Relative to fusion-origin-16000, the three primary differences are −0.000 / −0.001 / −0.001 dB. [Quality and V7 comparisons](../../results/orientation-decoder-16480/paired-primary.json) · [Matched photo and camera observations](../../results/orientation-decoder-16480/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/orientation-decoder-16480/fixed-run.json) · [Cab and JPEGs](../../results/orientation-decoder-16480/cab.png) · [Foliage, sky and fence](../../results/orientation-decoder-16480/platform.png) · [Plaque](../../results/orientation-decoder-16480/plaque.png) · [IFC 700](../../results/orientation-decoder-16480/ifc-iso700.png) · [1600](../../results/orientation-decoder-16480/ifc-iso1600.png) · [2500](../../results/orientation-decoder-16480/ifc-iso2500.png) · [Four exact targets](../../results/orientation-decoder-16480/exact-targets.png) · [Other cameras](../../results/orientation-decoder-16480/three-cameras.png) · [Six-repeat SNR](../../results/orientation-decoder-16480/confirm-snr.json) · [Exact crop provenance](../../results/orientation-decoder-16480/triplets.json)

![Spatial orientation output 16.48k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/orientation-decoder-16480/target-1.png)

![Spatial orientation output 16.48k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/orientation-decoder-16480/target-2.png)

## Fitted repeat-aware RGB kernel

One analytic fit of the existing 1,728 RGB kernel coefficients uses a ground-truth and repeat-variance design with independent whole-scene validation. Checkpoint SHA256 `1e19e575292c0a12af1eabe6c475aecbfcf263c7da9514eaf7dc371b4fe383ef`. 16,000 reference-trajectory updates, 129,743 examples and 18,875.9 measured seconds. [Training data, weights, time and parent](../../results/repeat-kernel-16000/training.json) · [Archive and source binding](../../results/repeat-kernel-16000/checkpoint.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/repeat-kernel-16000/fixed-run.json) · [Cab and JPEGs](../../results/repeat-kernel-16000/cab.png) · [Foliage, sky and fence](../../results/repeat-kernel-16000/platform.png) · [Plaque](../../results/repeat-kernel-16000/plaque.png) · [IFC 700](../../results/repeat-kernel-16000/ifc-iso700.png) · [1600](../../results/repeat-kernel-16000/ifc-iso1600.png) · [2500](../../results/repeat-kernel-16000/ifc-iso2500.png) · [Four exact targets](../../results/repeat-kernel-16000/exact-targets.png) · [Other cameras](../../results/repeat-kernel-16000/three-cameras.png) · [Six-repeat SNR](../../results/repeat-kernel-16000/confirm-snr.json) · [Exact crop provenance](../../results/repeat-kernel-16000/triplets.json)

![Fitted repeat-aware RGB kernel, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/repeat-kernel-16000/target-1.png)

![Fitted repeat-aware RGB kernel, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/repeat-kernel-16000/target-2.png)

## Transported camera training 20k

All decoder weights continue from continuous 16k with physical radiance scoring, transported read origin, wider read noise and fading direct photographic imitation. Checkpoint SHA256 `16dd625b31db2cd743604816cd8e124cd810f98b758da14f1c61ecc60c302d8a`. 20,000 reference-trajectory updates, 160,000 examples and 25,678.4 measured seconds. [Training data, weights, time and parent](../../results/physical-camera-20000/training.json) · [Archive and source binding](../../results/physical-camera-20000/checkpoint.json)

Photo PSNR differs from Quality by −0.002 dB (paired 95% interval −0.015 to +0.011). Relative to camera-fusion-16000, the three primary differences are −0.023 / +0.010 / +0.024 dB. [Quality and V7 comparisons](../../results/physical-camera-20000/paired-primary.json) · [Matched photo and camera observations](../../results/physical-camera-20000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/physical-camera-20000/fixed-run.json) · [Cab and JPEGs](../../results/physical-camera-20000/cab.png) · [Foliage, sky and fence](../../results/physical-camera-20000/platform.png) · [Plaque](../../results/physical-camera-20000/plaque.png) · [IFC 700](../../results/physical-camera-20000/ifc-iso700.png) · [1600](../../results/physical-camera-20000/ifc-iso1600.png) · [2500](../../results/physical-camera-20000/ifc-iso2500.png) · [Four exact targets](../../results/physical-camera-20000/exact-targets.png) · [Other cameras](../../results/physical-camera-20000/three-cameras.png) · [Six-repeat SNR](../../results/physical-camera-20000/confirm-snr.json)

![Transported camera training 20k, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/physical-camera-20000/fixed-triplet-1.png)

![Transported camera training 20k, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/physical-camera-20000/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/physical-camera-20000/fixed-triplets.json)

## Transported camera training 24k

All decoder weights continue on the same camera and optical mixture through 24k. Checkpoint SHA256 `cfd1b3aef362c5aa1fb444675aaef251d7a5fe71a2272edc4ed6c7bd17531f0b`. 24,000 reference-trajectory updates, 192,000 examples and 30,864.9 measured seconds. [Training data, weights, time and parent](../../results/physical-camera-24000/training.json) · [Archive and source binding](../../results/physical-camera-24000/checkpoint.json)

Photo PSNR differs from Quality by +0.002 dB (paired 95% interval −0.011 to +0.013). Relative to camera-fusion-16000, the three primary differences are −0.019 / −0.002 / +0.084 dB. [Quality and V7 comparisons](../../results/physical-camera-24000/paired-primary.json) · [Matched photo and camera observations](../../results/physical-camera-24000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/physical-camera-24000/fixed-run.json) · [Cab and JPEGs](../../results/physical-camera-24000/cab.png) · [Foliage, sky and fence](../../results/physical-camera-24000/platform.png) · [Plaque](../../results/physical-camera-24000/plaque.png) · [IFC 700](../../results/physical-camera-24000/ifc-iso700.png) · [1600](../../results/physical-camera-24000/ifc-iso1600.png) · [2500](../../results/physical-camera-24000/ifc-iso2500.png) · [Four exact targets](../../results/physical-camera-24000/exact-targets.png) · [Other cameras](../../results/physical-camera-24000/three-cameras.png) · [Six-repeat SNR](../../results/physical-camera-24000/confirm-snr.json)

![Transported camera training 24k, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/physical-camera-24000/fixed-triplet-1.png)

![Transported camera training 24k, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/physical-camera-24000/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/physical-camera-24000/fixed-triplets.json)

## Camera sources 28k

The camera-source trajectory was saved at 28k before reassigning A100 capacity to the wider read-noise continuation. Checkpoint SHA256 `48b8fe518c420c90d2da74b47176292a2cb36688635aa4e63a2ecaa08b1957ef`. 28,000 reference-trajectory updates, 224,000 examples and 33,379.0 measured seconds. [Training data, weights, time and parent](../../results/source-radiance-28000/training.json) · [Archive and source binding](../../results/source-radiance-28000/checkpoint.json)

Photo PSNR differs from Quality by +0.024 dB (paired 95% interval +0.012 to +0.035). Relative to camera-fusion-16000, the three primary differences are +0.003 / −0.043 / −0.215 dB. [Quality and V7 comparisons](../../results/source-radiance-28000/paired-primary.json) · [Matched photo and camera observations](../../results/source-radiance-28000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/source-radiance-28000/fixed-run.json) · [Cab and JPEGs](../../results/source-radiance-28000/cab.png) · [Foliage, sky and fence](../../results/source-radiance-28000/platform.png) · [Plaque](../../results/source-radiance-28000/plaque.png) · [IFC 700](../../results/source-radiance-28000/ifc-iso700.png) · [1600](../../results/source-radiance-28000/ifc-iso1600.png) · [2500](../../results/source-radiance-28000/ifc-iso2500.png) · [Four exact targets](../../results/source-radiance-28000/exact-targets.png) · [Other cameras](../../results/source-radiance-28000/three-cameras.png) · [Wire leakage](../../results/source-radiance-28000/crossing-leakage.json) · [Six-repeat SNR](../../results/source-radiance-28000/confirm-snr.json) · [Exact crop provenance](../../results/source-radiance-28000/triplets.json)

![Camera sources 28k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/source-radiance-28000/target-1.png)

![Camera sources 28k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/source-radiance-28000/target-2.png)

## Orientation teacher 12k

The training teacher averages registered Bayer rotations and reflections. The student performs one inference pass. Checkpoint SHA256 `2f5625737c60c73f2e9668009c53f69af08b03e81181b1355df7477bec009ca5`. 12,000 reference-trajectory updates, 96,000 examples and 14,474.6 measured seconds. [Training data, weights, time and parent](../../results/orientation-teacher-12000/training.json) · [Archive and source binding](../../results/orientation-teacher-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.007 dB (paired 95% interval −0.004 to +0.017). Relative to continuous-long-12000, the three primary differences are −0.002 / −0.014 / −0.022 dB. [Quality and V7 comparisons](../../results/orientation-teacher-12000/paired-primary.json) · [Matched photo and camera observations](../../results/orientation-teacher-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/orientation-teacher-12000/fixed-run.json) · [Cab and JPEGs](../../results/orientation-teacher-12000/cab.png) · [Foliage, sky and fence](../../results/orientation-teacher-12000/platform.png) · [Plaque](../../results/orientation-teacher-12000/plaque.png) · [IFC 700](../../results/orientation-teacher-12000/ifc-iso700.png) · [1600](../../results/orientation-teacher-12000/ifc-iso1600.png) · [2500](../../results/orientation-teacher-12000/ifc-iso2500.png) · [Four exact targets](../../results/orientation-teacher-12000/exact-targets.png) · [Tile stability](../../results/orientation-teacher-12000/grid.json) · [Sky transfer](../../results/orientation-teacher-12000/real-sky-transfer.json) · [Other cameras](../../results/orientation-teacher-12000/three-cameras.png) · [Wire leakage](../../results/orientation-teacher-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/orientation-teacher-12000/confirm-snr.json) · [Exact crop provenance](../../results/orientation-teacher-12000/triplets.json)

![Orientation teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/orientation-teacher-12000/target-1.png)

![Orientation teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/orientation-teacher-12000/target-2.png)

## Unified V7 teacher 12k

V7 supplies the optical-batch training target in the calibrated scene coordinates. Checkpoint SHA256 `58ff1ac187fa2ff21b9ace2b22955129018d304963b1897b9c1d67f6fc16ed9f`. 12,000 reference-trajectory updates, 96,000 examples and 14,607.5 measured seconds. [Training data, weights, time and parent](../../results/frame-teacher-12000/training.json) · [Archive and source binding](../../results/frame-teacher-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.006 dB (paired 95% interval −0.004 to +0.015). Relative to identifiable-psf-12000, the three primary differences are −0.002 / −0.006 / +0.018 dB. [Quality and V7 comparisons](../../results/frame-teacher-12000/paired-primary.json) · [Matched photo and camera observations](../../results/frame-teacher-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/frame-teacher-12000/fixed-run.json) · [Cab and JPEGs](../../results/frame-teacher-12000/cab.png) · [Foliage, sky and fence](../../results/frame-teacher-12000/platform.png) · [Plaque](../../results/frame-teacher-12000/plaque.png) · [IFC 700](../../results/frame-teacher-12000/ifc-iso700.png) · [1600](../../results/frame-teacher-12000/ifc-iso1600.png) · [2500](../../results/frame-teacher-12000/ifc-iso2500.png) · [Four exact targets](../../results/frame-teacher-12000/exact-targets.png) · [Tile stability](../../results/frame-teacher-12000/grid.json) · [Sky transfer](../../results/frame-teacher-12000/real-sky-transfer.json) · [Other cameras](../../results/frame-teacher-12000/three-cameras.png) · [Wire leakage](../../results/frame-teacher-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/frame-teacher-12000/confirm-snr.json) · [Exact crop provenance](../../results/frame-teacher-12000/triplets.json)

![Unified V7 teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/frame-teacher-12000/target-1.png)

![Unified V7 teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/frame-teacher-12000/target-2.png)

## Joint PSF output 12k

End-to-end training includes the fitted PSF output kernel and the calibrated V7 teacher. Checkpoint SHA256 `1fd05b3f723585624cf94d6b965c7bbfddad85880f564271816fdc175c495c9e`. 12,000 reference-trajectory updates, 96,000 examples and 12,019.1 measured seconds. [Training data, weights, time and parent](../../results/measured-output-12000/training.json) · [Archive and source binding](../../results/measured-output-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.005 dB (paired 95% interval −0.004 to +0.015). Relative to frame-teacher-12000, the three primary differences are −0.000 / +0.000 / −0.059 dB. [Quality and V7 comparisons](../../results/measured-output-12000/paired-primary.json) · [Matched photo and camera observations](../../results/measured-output-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/measured-output-12000/fixed-run.json) · [Cab and JPEGs](../../results/measured-output-12000/cab.png) · [Foliage, sky and fence](../../results/measured-output-12000/platform.png) · [Plaque](../../results/measured-output-12000/plaque.png) · [IFC 700](../../results/measured-output-12000/ifc-iso700.png) · [1600](../../results/measured-output-12000/ifc-iso1600.png) · [2500](../../results/measured-output-12000/ifc-iso2500.png) · [Four exact targets](../../results/measured-output-12000/exact-targets.png) · [Tile stability](../../results/measured-output-12000/grid.json) · [Sky transfer](../../results/measured-output-12000/real-sky-transfer.json) · [Other cameras](../../results/measured-output-12000/three-cameras.png) · [Wire leakage](../../results/measured-output-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/measured-output-12000/confirm-snr.json) · [Exact crop provenance](../../results/measured-output-12000/triplets.json)

![Joint PSF output 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/measured-output-12000/target-1.png)

![Joint PSF output 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/measured-output-12000/target-2.png)

## Independent teacher exposure 12k

A new photon and electronic readout of the same synthetic scene supplies optical and photo distillation targets. Teacher-relative accuracy remains measured on the student observation. Checkpoint SHA256 `e05521498c7cf21f725e03ee0960ed2e45573103db12bd2a88d691e65ab164c4`. 12,000 reference-trajectory updates, 96,000 examples and 14,355.4 measured seconds. [Training data, weights, time and parent](../../results/independent-teacher-12000/training.json) · [Archive and source binding](../../results/independent-teacher-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.005 dB (paired 95% interval −0.005 to +0.015). Relative to frame-teacher-12000, the three primary differences are −0.001 / −0.008 / −0.028 dB. [Quality and V7 comparisons](../../results/independent-teacher-12000/paired-primary.json) · [Matched photo and camera observations](../../results/independent-teacher-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/independent-teacher-12000/fixed-run.json) · [Cab and JPEGs](../../results/independent-teacher-12000/cab.png) · [Foliage, sky and fence](../../results/independent-teacher-12000/platform.png) · [Plaque](../../results/independent-teacher-12000/plaque.png) · [IFC 700](../../results/independent-teacher-12000/ifc-iso700.png) · [1600](../../results/independent-teacher-12000/ifc-iso1600.png) · [2500](../../results/independent-teacher-12000/ifc-iso2500.png) · [Four exact targets](../../results/independent-teacher-12000/exact-targets.png) · [Other cameras](../../results/independent-teacher-12000/three-cameras.png) · [Six-repeat SNR](../../results/independent-teacher-12000/confirm-snr.json)

![Independent teacher exposure 12k, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/independent-teacher-12000/fixed-triplet-1.png)

![Independent teacher exposure 12k, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/independent-teacher-12000/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/independent-teacher-12000/fixed-triplets.json)

## Proper radiance score 12k

A noise-calibrated Bregman score on ordinary, native and paired images supplies a conditional-mean radiance gradient. Checkpoint SHA256 `1808b32c2913fd99a121d642f5e5ca9da914c6eb70614c0a1cff8362c4f6beb6`. 12,000 reference-trajectory updates, 96,000 examples and 14,828.7 measured seconds. [Training data, weights, time and parent](../../results/radiance-mean-12000/training.json) · [Archive and source binding](../../results/radiance-mean-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.005 dB (paired 95% interval −0.005 to +0.014). Relative to frame-teacher-12000, the three primary differences are −0.001 / −0.001 / −0.015 dB. [Quality and V7 comparisons](../../results/radiance-mean-12000/paired-primary.json) · [Matched photo and camera observations](../../results/radiance-mean-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/radiance-mean-12000/fixed-run.json) · [Cab and JPEGs](../../results/radiance-mean-12000/cab.png) · [Foliage, sky and fence](../../results/radiance-mean-12000/platform.png) · [Plaque](../../results/radiance-mean-12000/plaque.png) · [IFC 700](../../results/radiance-mean-12000/ifc-iso700.png) · [1600](../../results/radiance-mean-12000/ifc-iso1600.png) · [2500](../../results/radiance-mean-12000/ifc-iso2500.png) · [Four exact targets](../../results/radiance-mean-12000/exact-targets.png) · [Other cameras](../../results/radiance-mean-12000/three-cameras.png) · [Six-repeat SNR](../../results/radiance-mean-12000/confirm-snr.json) · [Exact crop provenance](../../results/radiance-mean-12000/triplets.json)

![Proper radiance score 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/radiance-mean-12000/target-1.png)

![Proper radiance score 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/radiance-mean-12000/target-2.png)

## Higher decoder rate 12k

The decoder learning rate is four times higher while the calibrated optical group keeps the matched peak rate. Checkpoint SHA256 `52fc2e767e9a42eff40d70dbeb2382cd1175f822a6dcbc104a18b2c526c15d27`. 12,000 reference-trajectory updates, 96,000 examples and 13,797.2 measured seconds. [Training data, weights, time and parent](../../results/decoder-rate-12000/training.json) · [Archive and source binding](../../results/decoder-rate-12000/checkpoint.json)

Photo PSNR differs from Quality by −0.045 dB (paired 95% interval −0.060 to −0.031). Relative to frame-teacher-12000, the three primary differences are −0.051 / +0.006 / +0.194 dB. [Quality and V7 comparisons](../../results/decoder-rate-12000/paired-primary.json) · [Matched photo and camera observations](../../results/decoder-rate-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/decoder-rate-12000/fixed-run.json) · [Cab and JPEGs](../../results/decoder-rate-12000/cab.png) · [Foliage, sky and fence](../../results/decoder-rate-12000/platform.png) · [Plaque](../../results/decoder-rate-12000/plaque.png) · [IFC 700](../../results/decoder-rate-12000/ifc-iso700.png) · [1600](../../results/decoder-rate-12000/ifc-iso1600.png) · [2500](../../results/decoder-rate-12000/ifc-iso2500.png) · [Four exact targets](../../results/decoder-rate-12000/exact-targets.png) · [Tile stability](../../results/decoder-rate-12000/grid.json) · [Other cameras](../../results/decoder-rate-12000/three-cameras.png) · [Wire leakage](../../results/decoder-rate-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/decoder-rate-12000/confirm-snr.json) · [Exact crop provenance](../../results/decoder-rate-12000/triplets.json)

![Higher decoder rate 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/decoder-rate-12000/target-1.png)

![Higher decoder rate 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/decoder-rate-12000/target-2.png)

## Photographic contrast and read noise 12k

Four exposures cross two amplitudes of photographed detail with two electronic readings of the same photoelectrons. Checkpoint SHA256 `979ddf9c8ec581313e973659ae9904b5fd725c9513e2df0b94236fe326eeab6e`. 12,000 reference-trajectory updates, 96,000 examples and 13,830.8 measured seconds. [Training data, weights, time and parent](../../results/differential-photo-12000/training.json) · [Archive and source binding](../../results/differential-photo-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.006 dB (paired 95% interval −0.004 to +0.016). Relative to frame-teacher-12000, the three primary differences are +0.001 / +0.012 / +0.014 dB. [Quality and V7 comparisons](../../results/differential-photo-12000/paired-primary.json) · [Matched photo and camera observations](../../results/differential-photo-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/differential-photo-12000/fixed-run.json) · [Cab and JPEGs](../../results/differential-photo-12000/cab.png) · [Foliage, sky and fence](../../results/differential-photo-12000/platform.png) · [Plaque](../../results/differential-photo-12000/plaque.png) · [IFC 700](../../results/differential-photo-12000/ifc-iso700.png) · [1600](../../results/differential-photo-12000/ifc-iso1600.png) · [2500](../../results/differential-photo-12000/ifc-iso2500.png) · [Four exact targets](../../results/differential-photo-12000/exact-targets.png) · [Tile stability](../../results/differential-photo-12000/grid.json) · [Other cameras](../../results/differential-photo-12000/three-cameras.png) · [Wire leakage](../../results/differential-photo-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/differential-photo-12000/confirm-snr.json) · [Exact crop provenance](../../results/differential-photo-12000/triplets.json)

![Photographic contrast and read noise 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/differential-photo-12000/target-1.png)

![Photographic contrast and read noise 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/differential-photo-12000/target-2.png)

## Photographic contrast and read noise 16k

The crossed-exposure trajectory continues through 16k updates. Checkpoint SHA256 `530a7ada21fc2b64ec58e269914ac0b944f28a22c3487a213d7cf92f18a02ba2`. 16,000 reference-trajectory updates, 128,000 examples and 20,112.4 measured seconds. [Training data, weights, time and parent](../../results/differential-photo-16000/training.json) · [Archive and source binding](../../results/differential-photo-16000/checkpoint.json)

Photo PSNR differs from Quality by +0.006 dB (paired 95% interval −0.005 to +0.017). Relative to frame-teacher-12000, the three primary differences are +0.001 / −0.011 / +0.052 dB. [Quality and V7 comparisons](../../results/differential-photo-16000/paired-primary.json) · [Matched photo and camera observations](../../results/differential-photo-16000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/differential-photo-16000/fixed-run.json) · [Cab and JPEGs](../../results/differential-photo-16000/cab.png) · [Foliage, sky and fence](../../results/differential-photo-16000/platform.png) · [Plaque](../../results/differential-photo-16000/plaque.png) · [IFC 700](../../results/differential-photo-16000/ifc-iso700.png) · [1600](../../results/differential-photo-16000/ifc-iso1600.png) · [2500](../../results/differential-photo-16000/ifc-iso2500.png) · [Four exact targets](../../results/differential-photo-16000/exact-targets.png) · [Other cameras](../../results/differential-photo-16000/three-cameras.png) · [Six-repeat SNR](../../results/differential-photo-16000/confirm-snr.json)

![Photographic contrast and read noise 16k, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/differential-photo-16000/fixed-triplet-1.png)

![Photographic contrast and read noise 16k, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/differential-photo-16000/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/differential-photo-16000/fixed-triplets.json)

## Woven material 12k

Half of the generic factorial draws use antialiased, shaded cylindrical strands with independently occluded ends. Checkpoint SHA256 `c15f25031449cfe183a5df950da45be9d8117aa509cd6b523929cd0507d0607b`. 12,000 reference-trajectory updates, 96,000 examples and 14,127.7 measured seconds. [Training data, weights, time and parent](../../results/woven-frame-12000/training.json) · [Archive and source binding](../../results/woven-frame-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.005 dB (paired 95% interval −0.005 to +0.016). Relative to frame-teacher-12000, the three primary differences are −0.000 / −0.002 / −0.019 dB. [Quality and V7 comparisons](../../results/woven-frame-12000/paired-primary.json) · [Matched photo and camera observations](../../results/woven-frame-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/woven-frame-12000/fixed-run.json) · [Cab and JPEGs](../../results/woven-frame-12000/cab.png) · [Foliage, sky and fence](../../results/woven-frame-12000/platform.png) · [Plaque](../../results/woven-frame-12000/plaque.png) · [IFC 700](../../results/woven-frame-12000/ifc-iso700.png) · [1600](../../results/woven-frame-12000/ifc-iso1600.png) · [2500](../../results/woven-frame-12000/ifc-iso2500.png) · [Four exact targets](../../results/woven-frame-12000/exact-targets.png) · [Other cameras](../../results/woven-frame-12000/three-cameras.png) · [Wire leakage](../../results/woven-frame-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/woven-frame-12000/confirm-snr.json) · [Exact crop provenance](../../results/woven-frame-12000/triplets.json)

![Woven material 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/woven-frame-12000/target-1.png)

![Woven material 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/woven-frame-12000/target-2.png)

## Woven material 16k

The woven-material continuation uses the same training mixture through 16k. Checkpoint SHA256 `b7ed8837cbd7631144f87f4c1f9cee24a2a63c5bae084c6149a7b420300f26a1`. 16,000 reference-trajectory updates, 128,000 examples and 21,179.7 measured seconds. [Training data, weights, time and parent](../../results/woven-frame-16000/training.json) · [Archive and source binding](../../results/woven-frame-16000/checkpoint.json)

Photo PSNR differs from Quality by +0.011 dB (paired 95% interval −0.001 to +0.022). Relative to frame-teacher-12000, the three primary differences are +0.005 / −0.038 / +0.055 dB. [Quality and V7 comparisons](../../results/woven-frame-16000/paired-primary.json) · [Matched photo and camera observations](../../results/woven-frame-16000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/woven-frame-16000/fixed-run.json) · [Cab and JPEGs](../../results/woven-frame-16000/cab.png) · [Foliage, sky and fence](../../results/woven-frame-16000/platform.png) · [Plaque](../../results/woven-frame-16000/plaque.png) · [IFC 700](../../results/woven-frame-16000/ifc-iso700.png) · [1600](../../results/woven-frame-16000/ifc-iso1600.png) · [2500](../../results/woven-frame-16000/ifc-iso2500.png) · [Four exact targets](../../results/woven-frame-16000/exact-targets.png) · [Other cameras](../../results/woven-frame-16000/three-cameras.png) · [Six-repeat SNR](../../results/woven-frame-16000/confirm-snr.json)

![Woven material 16k, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/woven-frame-16000/fixed-triplet-1.png)

![Woven material 16k, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/woven-frame-16000/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/woven-frame-16000/fixed-triplets.json)

## Unified V7 teacher 24k

The V7 optical teacher training trajectory continues to 24k. Checkpoint SHA256 `9df07635901cf87562b2851c93fc228f6fcffd9b1b3ac4c907e9a4d69af22f18`. 24,000 reference-trajectory updates, 192,000 examples and 33,153.6 measured seconds. [Training data, weights, time and parent](../../results/frame-teacher-24000/training.json) · [Archive and source binding](../../results/frame-teacher-24000/checkpoint.json)

Photo PSNR differs from Quality by +0.023 dB (paired 95% interval +0.011 to +0.034). Relative to frame-teacher-12000, the three primary differences are +0.017 / −0.041 / −0.016 dB. [Quality and V7 comparisons](../../results/frame-teacher-24000/paired-primary.json) · [Matched photo and camera observations](../../results/frame-teacher-24000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/frame-teacher-24000/fixed-run.json) · [Cab and JPEGs](../../results/frame-teacher-24000/cab.png) · [Foliage, sky and fence](../../results/frame-teacher-24000/platform.png) · [Plaque](../../results/frame-teacher-24000/plaque.png) · [IFC 700](../../results/frame-teacher-24000/ifc-iso700.png) · [1600](../../results/frame-teacher-24000/ifc-iso1600.png) · [2500](../../results/frame-teacher-24000/ifc-iso2500.png) · [Four exact targets](../../results/frame-teacher-24000/exact-targets.png) · [Other cameras](../../results/frame-teacher-24000/three-cameras.png) · [Six-repeat SNR](../../results/frame-teacher-24000/confirm-snr.json)

![Unified V7 teacher 24k, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/frame-teacher-24000/fixed-triplet-1.png)

![Unified V7 teacher 24k, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/frame-teacher-24000/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/frame-teacher-24000/fixed-triplets.json)

## PSF initialization 32k

The PSF-initialized trajectory continues with the full optical and camera mixture. Checkpoint SHA256 `66589da8af5e87802f28e362bd18fc8db7800d02182ecdde2b58a2b451054d27`. 32,000 reference-trajectory updates, 256,000 examples and 40,017.6 measured seconds. [Training data, weights, time and parent](../../results/psf-initialized-32000/training.json) · [Archive and source binding](../../results/psf-initialized-32000/checkpoint.json)

The independent PSF initialization used 800 additional calibration updates on 3,200 examples. Its measured time is itemized in the training receipt.

Photo PSNR differs from Quality by +0.030 dB (paired 95% interval +0.018 to +0.042). Relative to psf-initialized-12000, the three primary differences are +0.023 / −0.024 / −0.061 dB. [Quality and V7 comparisons](../../results/psf-initialized-32000/paired-primary.json) · [Matched photo and camera observations](../../results/psf-initialized-32000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/psf-initialized-32000/fixed-run.json) · [Cab and JPEGs](../../results/psf-initialized-32000/cab.png) · [Foliage, sky and fence](../../results/psf-initialized-32000/platform.png) · [Plaque](../../results/psf-initialized-32000/plaque.png) · [IFC 700](../../results/psf-initialized-32000/ifc-iso700.png) · [1600](../../results/psf-initialized-32000/ifc-iso1600.png) · [2500](../../results/psf-initialized-32000/ifc-iso2500.png) · [Four exact targets](../../results/psf-initialized-32000/exact-targets.png) · [Other cameras](../../results/psf-initialized-32000/three-cameras.png) · [Six-repeat SNR](../../results/psf-initialized-32000/confirm-snr.json)

![PSF initialization 32k, noisy, Quality, matched decoder, trained decoder and exact Almaty rooftops target](../../results/psf-initialized-32000/fixed-triplet-1.png)

![PSF initialization 32k, noisy, Quality, matched decoder, trained decoder and exact Handorf façade target](../../results/psf-initialized-32000/fixed-triplet-2.png)

[Sensor coordinates, noise conditioning, display exposure and digests](../../results/psf-initialized-32000/fixed-triplets.json)

Separating the seven photographic conditions changes the interpretation of the 32k mean. The ADC-only gain is +0.288 dB. The six conditions with added noise average −0.0127 dB versus Quality (paired 95% interval −0.0252 to −0.0007). The ISO 100, 1600 and 12800 prior conditions gain 0.018, 0.002 and 0.002 dB, while the highlight condition loses 0.102 dB. The circular-pupil decoder averages −0.0206 dB on the six noisy conditions. Every interval resamples the same 427 source photographs across its included conditions and four Bayer arrangements. [32k per-condition scores](../../results/psf-initialized-32000/photo-conditions.json) · [Circular-pupil per-condition scores](../../results/circular-pupil-576/photo-conditions.json)

With the common refined radial prior and f/9 diffraction width the 32k decoder resolves the plaque stars at 3.64 px with 0.084 px median RGB separation. The 6k crossed Bayer model measures 2.96 px and resolves more of the JPEG-aligned detail in the lettering, foliage and rim. [32k native plaque and camera JPEG](../../results/psf-initialized-32000/calibrated-plaque-camera.png) · [All six regions and optical controls](single-decoder-comparison.md#calibrated-real-optics-and-known-sharp-targets)

On GB10, the 32k CLI exported the 102 MP cab RAF in 34.07 and 34.03 seconds using its own 1024-pixel TensorRT engine. Quality took 30.62 and 30.41 seconds on the same RAW, a 11.6% mean time penalty for the 32k model. Repeats with each policy produced identical TIFFs. [End-to-end commands and receipts](../../results/psf-initialized-32000/runtime/timings.json.gz) · [Engine validation and numerical error](../../results/psf-initialized-32000/runtime/benchmark.json)

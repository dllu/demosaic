# Camera training and optical teacher comparisons

Quality reaches 37.247 dB on 427 photos and 54.337 / 53.978 dB on the known and unseen measured-camera panels. All primary and repeat-noise scores below use blind single-view inference. The registered camera crops use the supplied lens metadata. [Standing panel definitions](../../performance-history.md) · [Matched 8k and 12k training controls](sensor-training-controls.md) · [Calibrated plaque and electronic response](optical-response.md#end-to-end-continuation-camera-averaging-and-the-calibrated-plaque)

| Endpoint | 427 photos | Known / unseen CFA | Six-repeat total SNR difference from Quality, low / middle / high |
| --- | --- | --- | --- |
| [Continuous noise 16k](../../results/continuous-long-16000/checkpoint.json) | 37.261 | 54.283 / 53.607 | −0.188 / −0.234 / −0.236 |
| [Projected teacher 12k](../../results/projected-teacher-12000/checkpoint.json) | 37.256 | 54.303 / 53.571 | −0.201 / −0.255 / −0.255 |
| [Measured PSF kernel 8k](../../results/measured-output-8000/checkpoint.json) | 37.243 | 54.342 / 53.606 | −0.206 / −0.247 / −0.225 |
| [PSF initialization 12k](../../results/psf-initialized-12000/checkpoint.json) | 37.255 | 54.300 / 53.786 | −0.179 / −0.242 / −0.236 |
| [Weight average](../../results/camera-fusion-16000/checkpoint.json) | 37.268 | 54.291 / 53.649 | −0.188 / −0.242 / −0.227 |
| [Transported read origin](../../results/fusion-origin-16000/checkpoint.json) | Pending | Pending | Pending |
| [Orientation teacher 12k](../../results/orientation-teacher-12000/checkpoint.json) | 37.254 | 54.300 / 53.585 | −0.202 / −0.258 / −0.257 |
| [Unified V7 teacher 12k](../../results/frame-teacher-12000/checkpoint.json) | 37.253 | 54.294 / 53.606 | −0.202 / −0.253 / −0.253 |
| [Joint PSF output 12k](../../results/measured-output-12000/checkpoint.json) | 37.253 | 54.294 / 53.546 | −0.186 / −0.244 / −0.244 |
| [Higher decoder rate 12k](../../results/decoder-rate-12000/checkpoint.json) | Pending | Pending | Pending |
| [Photographic contrast and read noise 12k](../../results/differential-photo-12000/checkpoint.json) | Pending | Pending | Pending |

## Native detail and noise

The station/cab ISO 100 RAWs and independently processed JPEGs are photographic references. In the inspected continuations, the larger station fence has dark patches inside openings, and the weak diagonal in the cab fades under the horizontal bar. The overcast station sky stays smooth. The IFC helipad struts at +4 EV remain clearer at ISO 700 than at 2500. The two 16k models, projected-teacher and PSF-initialized models have faint low-frequency variation in the western ISO 700 sky. The weight average retains round dark fence openings. With the embedded lens profile its star tips and date remain softer than V7. Bark fissures, fur outlines and the Handorf beams persist, while the finer Almaty rooftop facets and brick joints merge. [Main station](../../gfx-qualitative.md) · [Cab reference exposures](../../gfx-green-mesh.md)

| Endpoint | Nominal left · right | Station fit, left · right | Star width / RGB spread, px | Bright overshoot |
| --- | --- | --- | --- | --- |
| [Continuous noise 16k](../../results/continuous-long-16000/cab-contrast.json) | 37%/23% · 42%/40% | 35%/31% · 41%/40% | 3.83 / 0.64 | 0.64% |
| [Projected teacher 12k](../../results/projected-teacher-12000/cab-contrast.json) | 39%/25% · 44%/39% | 38%/32% · 45%/41% | 3.86 / 0.66 | 0.60% |
| [Measured PSF kernel 8k](../../results/measured-output-8000/cab-contrast.json) | 42%/27% · 46%/41% | 39%/31% · 44%/40% | 3.22 / 0.59 | 3.97% |
| [PSF initialization 12k](../../results/psf-initialized-12000/cab-contrast.json) | 39%/26% · 43%/41% | 40%/36% · 46%/44% | 3.81 / 0.68 | 0.58% |
| [Weight average](../../results/camera-fusion-16000/cab-contrast.json) | 37%/24% · 44%/41% | 36%/34% · 43%/42% | 3.83 / 0.66 | 0.54% |
| [Orientation teacher 12k](../../results/orientation-teacher-12000/cab-contrast.json) | 39%/25% · 44%/40% | 38%/33% · 45%/42% | 3.87 / 0.66 | 0.60% |
| [Unified V7 teacher 12k](../../results/frame-teacher-12000/cab-contrast.json) | 39%/25% · 44%/40% | 39%/33% · 45%/43% | 3.92 / 0.66 | 0.65% |
| [Joint PSF output 12k](../../results/measured-output-12000/cab-contrast.json) | 40%/25% · 45%/41% | 40%/33% · 47%/43% | 3.12 / 0.58 | 4.53% |

The star statistics in this table use the fixed embedded lens profile. The independent full-sensor fit and diffraction-width experiment on DSCF3689 is reported separately. [Stars, text, shields and the matched camera JPEG](optical-response.md#calibrated-psf-response-at-supported-detector-sites)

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

Native visual inspection remains pending. The separate six-crop Q2, Sony and GFX 50R visual review remains pending.

## Orientation teacher 12k

The training teacher averages registered Bayer rotations and reflections. The student performs one inference pass. Checkpoint SHA256 `2f5625737c60c73f2e9668009c53f69af08b03e81181b1355df7477bec009ca5`. 12,000 reference-trajectory updates, 96,000 examples and 14,474.6 measured seconds. [Training data, weights, time and parent](../../results/orientation-teacher-12000/training.json) · [Archive and source binding](../../results/orientation-teacher-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.007 dB (paired 95% interval −0.004 to +0.017). Relative to continuous-long-12000, the three primary differences are −0.002 / −0.014 / −0.022 dB. [Quality and V7 comparisons](../../results/orientation-teacher-12000/paired-primary.json) · [Matched photo and camera observations](../../results/orientation-teacher-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/orientation-teacher-12000/fixed-run.json) · [Cab and JPEGs](../../results/orientation-teacher-12000/cab.png) · [Foliage, sky and fence](../../results/orientation-teacher-12000/platform.png) · [Plaque](../../results/orientation-teacher-12000/plaque.png) · [IFC 700](../../results/orientation-teacher-12000/ifc-iso700.png) · [1600](../../results/orientation-teacher-12000/ifc-iso1600.png) · [2500](../../results/orientation-teacher-12000/ifc-iso2500.png) · [Four exact targets](../../results/orientation-teacher-12000/exact-targets.png) · [Tile stability](../../results/orientation-teacher-12000/grid.json) · [Sky transfer](../../results/orientation-teacher-12000/real-sky-transfer.json) · [Other cameras](../../results/orientation-teacher-12000/three-cameras.png) · [Wire leakage](../../results/orientation-teacher-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/orientation-teacher-12000/confirm-snr.json) · [Exact crop provenance](../../results/orientation-teacher-12000/triplets.json)

![Orientation teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/orientation-teacher-12000/target-1.png)

![Orientation teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/orientation-teacher-12000/target-2.png)

## Unified V7 teacher 12k

V7 supplies the optical-batch training target in the calibrated scene coordinates. Checkpoint SHA256 `58ff1ac187fa2ff21b9ace2b22955129018d304963b1897b9c1d67f6fc16ed9f`. 12,000 reference-trajectory updates, 96,000 examples and 14,607.5 measured seconds. [Training data, weights, time and parent](../../results/frame-teacher-12000/training.json) · [Archive and source binding](../../results/frame-teacher-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.006 dB (paired 95% interval −0.004 to +0.015). Relative to identifiable-psf-12000, the three primary differences are −0.002 / −0.006 / +0.018 dB. [Quality and V7 comparisons](../../results/frame-teacher-12000/paired-primary.json) · [Matched photo and camera observations](../../results/frame-teacher-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/frame-teacher-12000/fixed-run.json) · [Cab and JPEGs](../../results/frame-teacher-12000/cab.png) · [Foliage, sky and fence](../../results/frame-teacher-12000/platform.png) · [Plaque](../../results/frame-teacher-12000/plaque.png) · [IFC 700](../../results/frame-teacher-12000/ifc-iso700.png) · [1600](../../results/frame-teacher-12000/ifc-iso1600.png) · [2500](../../results/frame-teacher-12000/ifc-iso2500.png) · [Four exact targets](../../results/frame-teacher-12000/exact-targets.png) · [Other cameras](../../results/frame-teacher-12000/three-cameras.png) · [Six-repeat SNR](../../results/frame-teacher-12000/confirm-snr.json) · [Exact crop provenance](../../results/frame-teacher-12000/triplets.json)

![Unified V7 teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/frame-teacher-12000/target-1.png)

![Unified V7 teacher 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/frame-teacher-12000/target-2.png)

## Joint PSF output 12k

End-to-end training includes the fitted PSF output kernel and the calibrated V7 teacher. Checkpoint SHA256 `1fd05b3f723585624cf94d6b965c7bbfddad85880f564271816fdc175c495c9e`. 12,000 reference-trajectory updates, 96,000 examples and 12,019.1 measured seconds. [Training data, weights, time and parent](../../results/measured-output-12000/training.json) · [Archive and source binding](../../results/measured-output-12000/checkpoint.json)

Photo PSNR differs from Quality by +0.005 dB (paired 95% interval −0.004 to +0.015). Relative to frame-teacher-12000, the three primary differences are −0.000 / +0.000 / −0.059 dB. [Quality and V7 comparisons](../../results/measured-output-12000/paired-primary.json) · [Matched photo and camera observations](../../results/measured-output-12000/matched-sensor-training.json)

Inspected all 37 fixed cases, both station scenes, all three IFC priors and the exact native targets. The separate Q2, Sony and GFX 50R review shows soft rock glints and window rims and a distinct GFX wall seam. [Registered crops and hashes](../../results/measured-output-12000/fixed-run.json) · [Cab and JPEGs](../../results/measured-output-12000/cab.png) · [Foliage, sky and fence](../../results/measured-output-12000/platform.png) · [Plaque](../../results/measured-output-12000/plaque.png) · [IFC 700](../../results/measured-output-12000/ifc-iso700.png) · [1600](../../results/measured-output-12000/ifc-iso1600.png) · [2500](../../results/measured-output-12000/ifc-iso2500.png) · [Four exact targets](../../results/measured-output-12000/exact-targets.png) · [Tile stability](../../results/measured-output-12000/grid.json) · [Other cameras](../../results/measured-output-12000/three-cameras.png) · [Wire leakage](../../results/measured-output-12000/crossing-leakage.json) · [Six-repeat SNR](../../results/measured-output-12000/confirm-snr.json) · [Exact crop provenance](../../results/measured-output-12000/triplets.json)

![Joint PSF output 12k, native noisy Bayer preview, geometric Quality, candidate and exact sunflower target](../../results/measured-output-12000/target-1.png)

![Joint PSF output 12k, native noisy Bayer preview, geometric Quality, candidate and exact dormer target](../../results/measured-output-12000/target-2.png)

## Higher decoder rate 12k

The decoder learning rate is four times higher while the calibrated optical group keeps the matched peak rate. Checkpoint SHA256 `52fc2e767e9a42eff40d70dbeb2382cd1175f822a6dcbc104a18b2c526c15d27`. 12,000 reference-trajectory updates, 96,000 examples and 13,797.2 measured seconds. [Training data, weights, time and parent](../../results/decoder-rate-12000/training.json) · [Archive and source binding](../../results/decoder-rate-12000/checkpoint.json)

Native visual inspection remains pending. The separate six-crop Q2, Sony and GFX 50R visual review remains pending.

## Photographic contrast and read noise 12k

Four exposures cross two amplitudes of photographed detail with two electronic readings of the same photoelectrons. Checkpoint SHA256 `979ddf9c8ec581313e973659ae9904b5fd725c9513e2df0b94236fe326eeab6e`. 12,000 reference-trajectory updates, 96,000 examples and 13,830.8 measured seconds. [Training data, weights, time and parent](../../results/differential-photo-12000/training.json) · [Archive and source binding](../../results/differential-photo-12000/checkpoint.json)

Native visual inspection remains pending. The separate six-crop Q2, Sony and GFX 50R visual review remains pending.

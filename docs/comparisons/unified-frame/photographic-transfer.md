# What independent texture supervision transfers to a real camera

The photograph-trained decoder improved both directions on held-out natural textures and lost contrast on both real Ochanomizu cab crops. It scores 37.24289 dB on all 427 photos, 54.22855 dB on known cameras and 53.86947 dB on unseen cameras. Its circular-pupil parent scores 37.26797 / 54.29474 / 53.89253 dB and Quality scores 37.24747 / 54.33708 / 53.97826 dB. The photo difference from Quality is -0.00458 dB (95% interval -0.01668 to +0.00711). [Paired scores](../../results/texture-transfer-768/paired-primary.json) · [History](../../performance-history.md)

The experiment fit rank-four updates to existing stem, early encoder, late decoder and RGB convolutions. The deployed network merges the fitted differences into one set of convolution weights. The effective weights use moving averages of the factors. A GB10 processed 4,497 training examples in 3,084.3 seconds over 768 updates. The objective separates the systematic complex response to photographed detail from repeat noise at 64- and 128-pixel windows on 256- and 384-pixel acquisitions. Ordinary photographs, registered camera observations, optics and flats share the training schedule. Checkpoint SHA256 `471867983d2814c89966f35560ffe29b30e4a12309f55f6302e070656c832303`. [Training, source hashes and domains](../../results/texture-transfer-768/training.json) · [Archived weights and resumable state](../../results/texture-transfer-768/checkpoint.json)

## Held-out measurements on photographed material

On 24 acquisitions from 21 independent multiple-structure photographs, the signed responses to the two target directions increase by 1.39 and 0.90 percentage points. The source-paired 95% interval for the second direction is +0.22 to +1.62 points. All models see the same 384-pixel exposure and are scored on its central 160 pixels. The clean scene determines each frequency. [Source-weighted estimates](../../results/texture-transfer-768/matched-context.json) · [All paired observations](../../results/texture-transfer-768/matched-context.json.gz)

A second independent replay uses 144 acquisitions and 779 single observations. For photographs with multiple structures the fitted model changes sensor PSNR by +0.059 dB and repeat-only SNR by -0.025 dB against its parent. The RMS response in the unchanged region of an occluded material changes by +0.27 DN16. These are separate outcomes from wire contrast. [All material and ordinary-photo results](../../results/texture-transfer-768/heldout-photos.json)

![Multiple-structure photograph, native noisy Bayer, Quality, parent, trained model and exact target](../../results/texture-transfer-768/photographic-multiple-triplet.png)

![Single-structure photograph at native scale](../../results/texture-transfer-768/photographic-single-triplet.png)

Both triplets use the same 112 × 112 native crop for every method. The first includes the fine blue dots and bright highlights of the photographed subject. The second has a broad gold surface with a narrow bright rim. The receipt identifies the underlying photographs, RAW, exposure, noise, camera matrix and exact crop. [Native crop provenance](../../results/texture-transfer-768/heldout-photos.json)

## Real mesh, CA and smooth regions

At nominal ISO 6400 the fitted decoder retains 48.2% / 27.6% left and 57.0% / 47.1% right. The station-fit values are 45.8% / 36.7% left and 54.8% / 47.0% right. The independent ISO 100 exposure has a different aperture. Below the rail, the weak diagonal fades on the left. The right crop still shows two families. In the larger station fence, dark hollows persist at the crossings. The overcast sky remains visually smooth. [Cab, ISO 100 exposure and camera JPEGs](../../results/texture-transfer-768/cab.png) · [Registered station crops](../../results/texture-transfer-768/platform.png)

With calibrated CA and the aperture-derived diffraction width, the central plaque row has 3.083-pixel median transition width, 0.095-pixel median RGB midpoint spread and 1.74% maximum bright overshoot. The numeral shadows and rounded letter edges remain visible. The camera JPEG shows stronger relief on the numerals. At IFC +4 EV, the dark truss loses separation as conditioning rises from ISO 700 to 2500. The inspected tower edge shows no bright contour extending into the sky. The Q2 rock glints are soft, the Sony fuselage clips near white, and the GFX 50R stone seam stays visible. [Plaque and camera JPEG](../../results/texture-transfer-768/calibrated-plaque-camera.png) · [Measured star row](../../results/texture-transfer-768/calibrated-plaque-camera.json) · [IFC at ISO 700](../../results/texture-transfer-768/ifc-iso700.png) · [ISO 1600](../../results/texture-transfer-768/ifc-iso1600.png) · [ISO 2500](../../results/texture-transfer-768/ifc-iso2500.png) · [Six other-camera crops](../../results/texture-transfer-768/three-cameras.png)

## Six independent reads on 512 photographs

| Sensor score relative to Quality | Low gain | Middle gain | High gain |
| --- | ---: | ---: | ---: |
| Total, historical reference white | -0.239 dB | -0.278 dB | -0.267 dB |
| Repeat-only | -0.174 dB | -0.232 dB | -0.303 dB |

The legacy score includes target disagreement above reference white. Repeat-only SNR uses the variance between observations. [All 1,536 source and noise-level observations](../../results/texture-transfer-768/confirm-snr.json)

| Target domain and score | Low gain | Middle gain | High gain |
| --- | ---: | ---: | ---: |
| Pre-white sensor radiance, total | +0.276 dB | +0.162 dB | +0.124 dB |
| Pre-white sensor radiance, repeat | -0.174 dB | -0.232 dB | -0.303 dB |
| Common bounded rendering, total | +0.054 dB | +0.002 dB | -0.024 dB |
| Common bounded rendering, repeat | +0.030 dB | -0.144 dB | -0.200 dB |

Both methods reconstructed all six reads of the same 512 sources for this test. Comparing to physical sensor radiance favors the unified model at all three gains. Applying a common bounded rendering to both predictions gives a smaller low-gain advantage and a high-gain loss. [Target definitions, paired intervals and source-level observations](../../results/texture-transfer-768/target-domains.json) · [A100 inputs and evaluator](../../results/texture-transfer-768/physical-device.json)

The earlier stacked Optical Joint model recovers 65.5% on the faint nominal left cab diagonal. In this separate photographic test its second-direction response is 59.7%, compared with 60.3% for the circular-pupil decoder. The large gain on this particular cab does not carry over to the other photographed materials. [Matched natural surfaces](../../results/texture-transfer-768/matched-context.json) · [Registered cab comparison](../../results/texture-transfer-768/cab-contrast.json)

## Transferring only the filter response to independent noise

The same circular-pupil decoder can use a subset of the photographic donor’s learned filter changes. We estimated separate covariances for independent sensor noise and changes to a photographed surface, then solved for an update to ten existing early convolutions. There were 96 calibration acquisitions, 768 observations and zero gradient updates. Collection and solving took 471.1 s on GB10. The frozen model has the same layers and parameter count as its parent. Checkpoint SHA256 `b2bb77692fd24a9be39bc4cc4db6ea9b99985a1d3ad6c70d7af1c986fe34b119`. [Measured transfer by layer](../../results/covariance-transfer-96/fit.json) · [Both archived weights](../../results/covariance-transfer-96/checkpoint.json) · [Data, donors and timing](../../results/covariance-transfer-96/training.json)

On 427 photos the model scores 37.26727 dB. It beats Quality on 297 of 427, by +0.01979 dB on average (paired 95% interval +0.00868 to +0.03043). Its known/unseen camera means are 54.26650 / 53.94997 dB. Relative to the circular-pupil parent these change by -0.028 / +0.057 dB. A scalar control with the same training-set response to noise scores 54.22947 / 54.01590 dB on the same 162 observations. [Paired photo and camera scores](../../results/covariance-transfer-96/paired-primary.json) · [Scalar control and four cab cases](../../results/covariance-transfer-96/matched-scalar.json)

| ISO 6400 vs independently exposed ISO 100 | Nominal left | Nominal right | Station-fit left | Station-fit right |
| --- | --- | --- | --- | --- |
| Quality | 6.0% / 7.6% | 18.8% / 12.4% | 15.0% / 16.6% | 24.3% / 19.9% |
| Noise-matched scalar | 48.4% / 26.0% | 56.7% / 44.6% | 44.1% / 31.9% | 53.0% / 43.8% |
| Noise covariance projection | 49.0% / 27.7% | 57.8% / 47.6% | 45.7% / 35.3% | 55.1% / 46.9% |

On a separate 144-acquisition replay, the projection raised signed response to the two multiple-structure interventions by 0.18 and 0.17 percentage points over the matched scalar. It lost 0.044 dB sensor PSNR and reduced the RMS response in unchanged pixels by 0.32 DN16. [Paired photographic and noise controls](../../results/covariance-transfer-96/heldout-photos.json)

The weaker nominal left diagonal remains below the circular-pupil parent’s 29.0%. On the plaque the median central transition is 3.113 px, the RGB midpoint spread is 0.099 px and maximum bright overshoot is 1.49%. The thin left wire fades under the rail. Fence crossings still have dark hollows. The station sky stays visually smooth and the plaque date retains its darker relief. [Plaque and camera JPEG](../../results/covariance-transfer-96/calibrated-plaque-camera.png) · [Both cab exposures and JPEGs](../../results/covariance-transfer-96/cab.png) · [Station fence and sky](../../results/covariance-transfer-96/platform.png) · [Q2, Sony and GFX 50R](../../results/covariance-transfer-96/three-cameras.png)

| Six-read SNR relative to Quality | Low gain | Middle gain | High gain |
| --- | ---: | ---: | ---: |
| Historical white, total | -0.229 dB | -0.260 dB | -0.248 dB |
| Physical radiance, total | +0.297 dB | +0.194 dB | +0.153 dB |
| Physical radiance, repeat | +0.022 dB | -0.125 dB | -0.197 dB |
| Common bounded render, total | +0.067 dB | +0.022 dB | -0.004 dB |

[All 512 sources, three noise levels, paired intervals and domain definitions](../../results/covariance-transfer-96/target-domains.json) · [Independent texture, noise and occluded-surface comparisons with the scalar control](../../results/covariance-transfer-96/heldout-photos.json)

![Exact Almaty rooftops, noisy input and restored native crops](../../results/covariance-transfer-96/fixed-triplet-1.png)

![Exact Handorf façade, noisy input and restored native crops](../../results/covariance-transfer-96/fixed-triplet-2.png)

The native triplets share sensor coordinates, display transform and conditioning across all methods. [Sources, exact regions, noise, display exposures and weight identities](../../results/covariance-transfer-96/fixed-triplets.json) · [37 fixed crops, including the three IFC exposures](../../results/covariance-transfer-96/fixed-run.json)

## What happens beyond a real strand ending in the simulator

Each model sees the same two RAW observations of a surface. One contains the test wire and the other omits it. The noise is coupled so the difference isolates the model’s response to that wire. On 96 crossings the other wire continues. On another 96 boundaries the test wire ends against a flat, an edge or a different texture. The exterior is 6–12 pixels beyond the true ending. We separately measured 96 flat or sloping surfaces.

| Model | Intact crossing, mean signed response | Beyond crossing, mean signed | Beyond crossing, p95 absolute | Beyond isolated ending, p95 absolute | Flat residual green / chroma, mean DN16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quality | 48.0% | 0.8% | 4.5% | 5.6% | 3.88 / 3.73 |
| Circular pupil | 95.4% | 6.6% | 20.8% | 15.1% | 3.89 / 3.94 |
| Photographic transfer | 96.4% | 6.3% | 19.7% | 15.4% | 4.21 / 3.98 |
| Noise covariance projection | 93.3% | 6.7% | 20.7% | 14.5% | 3.88 / 3.93 |
| Optical teacher 24k | 78.3% | 4.5% | 14.3% | 13.3% | 3.88 / 3.93 |
| Physical camera 24k | 76.4% | 4.4% | 13.9% | 11.3% | 3.98 / 3.90 |

The photographic fit changes average transfer past a crossing by -0.28 percentage points against its parent (paired 95% interval -0.37 to -0.20). Its flat green residual changes by +0.32 DN16 (+0.25 to +0.41). The native crossing board shows clearer intersections within the subject. On the isolated flat-ending board, faint diagonals extend beyond the wire. A smooth-looking sky on one capture is insufficient to rule out this texture transfer. [Crossing observations](../../results/unified-cfa-texture-controls/crossing.json) · [Boundary observations](../../results/unified-cfa-texture-controls/boundary.json) · [Flat and sloping surfaces](../../results/unified-cfa-texture-controls/flat.json) · [Paired uncertainty](../../results/unified-cfa-texture-controls/paired.json)

![Same interrupted wire observed by the six models](../../results/unified-cfa-texture-controls/boundary.png)

[Two-wire intersections and separate background](../../results/unified-cfa-texture-controls/crossing.png) · [Amplified flat residuals](../../results/unified-cfa-texture-controls/flat.png) · [Evaluator and checkpoint identities](../../results/unified-cfa-texture-controls/manifest.json)

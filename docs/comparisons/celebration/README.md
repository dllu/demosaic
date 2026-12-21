# Calibrated joint reconstruction of the Union Pacific plaque

[Compare embedded and refined Unified Stage 2 with V7 and geometric Quality](../unified-stage2/README.md#union-pacific) on the same plaque.

**Historical material-fit result.** The narrow profiles shown below came at the cost of flattening real tonal variation. The standalone Direct CA study revisits the full plaque, including photographic detail away from the stars. [New native comparison and sensor samples](../direct-ca/README.md)

On the three white stars in DSCF3689, calibrated Quality resolves six transitions with a median **1.32-pixel** 10–90% width. The same Quality weights followed by a cubic geometric correction using the identical per-pixel displacement field give **4.12 pixels**. Every channel at every crossing on the primary row and four adjacent rows meets the requested half-width criterion. The two tiny shields still have softer lettering than the camera JPEG.

![Native plaque with Quality plus the same refined radial field, joint CFA reconstruction, Quality plus a locally measured correction and camera JPEG](plaque.png)

Daniel Lawrence Lu photographed DSCF3689 on a Fujifilm GFX100S with the Laowa 180 mm at f/9, 1/170 s, ISO 250. The RAF panels show 475×244 native pixels at visible-sensor (8780, 3541), with as-shot white balance, the same camera matrix and +2 EV. The same-exposure Provia JPEG starts at (8772, 3536) and retains its original brightness. It supplies a photographic reference. The RAW and JPEG were decoded directly. The full-frame noise fit gives shot 0.0000606720 and read variance 0. The sign and its siblings are excluded from training. The sign was used to develop the inference policy, so the separate held-out tests matter.

## Star profiles

| On sensor row 3601 | Quality + embedded lens warp | Quality + locally measured warp | Quality + same radial field | Joint CFA |
| --- | ---: | ---: | ---: | ---: |
| Minimum to maximum width across six edges × RGB, pixels | 3.55–5.08 | 3.55–5.06 | 3.58–5.02 | **0.80–1.51** |
| Median width, pixels | 4.13 | 4.12 | 4.12 | **1.32** |
| Largest RGB midpoint separation, pixels | 0.973 | 0.215 | 0.363 | **<0.001** |

![Step fractions for the three stars on sensor row 3601, comparing Quality corrected after demosaicing with the identical radial field with calibrated joint reconstruction](transitions.png)

The horizontal axis retains the native pixel positions. For the overlay, each channel uses the median of five central paint samples as its bright level and three samples from the adjacent dark gap as its dark level. The dark sample for the third star ends before the raised plaque rim. No trace is shifted, smoothed, or scaled horizontally. Straight-line interpolation between native samples locates the 10%, 50% and 90% crossings. A one-sample jump therefore has a 0.8-pixel 10–90% width.

The largest **matched** width ratio was 40.52% on the primary row and 47.44% over rows 3599–3603 against the same-field geometric control. All 90 measurements also passed against the embedded-profile warp and against an independent local shift measured on the sign. Their worst ratios were 45.22% and 46.88%, respectively. Across these rows, the restored transitions had single crossings and zero measured overshoot, undershoot or reverse slope, including the extended shoulder check. The red, green and blue step fractions differed by less than 0.04% of a step around the transitions. These are properties of the reconstruction. The fit shares the boundary across channels, so the near-identical midpoints do not establish micrometer-scale accuracy of the real painted edge.

![As-shot white-balanced linear red, green and blue intensities without plateau normalization](profiles.png)

The stars reflect blue daylight under the as-shot white balance. The unnormalized signal preserves that tint. Independent high-pass registration over the whole plaque gives residual red/green and blue/green displacements of about 0.036 and 0.024 pixel. The date, large letters and both shields each measure below 0.08 pixel. At native size the red/cyan rims have disappeared from the stars and lettering. [Per-edge widths, signed profiles, registration and input receipts](metrics.json)

## What the reconstruction does

Quality supplies the spatially denoised camera-RGB estimate. The joint path reads the two nine-knot Fuji CA curves, evaluates them at absolute sensor positions, and refines their radial magnification with robust red/green and blue/green measurements across the frame. On this capture, 219 red and 215 blue patches qualified. Green is the reference grid. The geometric controls use cubic interpolation of the already demosaiced camera planes. One uses exactly the same refined radial field as the joint reconstruction. A second uses the unmodified RAF profile. A third uses the local raw-star shifts measured before this study, red (−1.33, +0.28) and blue (+0.26, −0.05) pixels.

The learned inverse receives the original packed samples, four individually rectified Bayer phase planes, red/blue displacement maps, white balance, phase identity and noise. It supplies fine-scale corrections where the signal supports them. On a resolved two-material contour, the joint fit estimates the material spectra and uses the original Bayer measurements at their calibrated positions to infer fractional coverage and its derivatives. A bounded mixture reconstructs the sharp boundary. Before sharing a plateau around a compact shape, the fit blurs a candidate material boundary back to the guide resolution and checks its residual against the guide. This preserves the shading on the lamp left of the sign. Extended contours also require a strong, consistently oriented gradient. A thin line with no resolved interior has weaker support for this model. Very faint writing and natural shading remain ambiguous. The option is deliberately separate from general-purpose Quality.

## Training and independent evidence

The new component started from random initialization. Its paired dataset uses **all 90,778 distinct train-split Commons photos** in the pinned full-corpus manifest. Each supplies a 2× linear crop with a photographic guard border. A sampled camera, field position, red and blue radial curves, wavelength-dependent optical blur, pixel integration, Bayer sampling, Poisson/read noise and ADC produce an observation. The aligned, sharply integrated camera RGB supplies the target. Training includes zero CA and imperfect nominal calibration. No camera JPEG supplies a training target.

Two shuffled passes over the same prepared observations produced **5,674 AdamW updates and 181,556 examples in 72.69 seconds of training** on the local GB10. The evaluated raw weights have SHA256 `0b0aa4dc0525c4f50c44b24d22d5b529d480457f33f5b4fb9a749c3888a725fe`. The composed Quality parent has SHA256 `9da928ef223df245d283932d8d56688784b9dd327a7d722fe7f7559648ba1d09`. Data preparation and image inference are separate from the training time. [Training receipt](../../results/ca-corpus-v1/training.json) · [Source-bound epoch and shard hashes](../../results/ca-corpus-v1/epoch.json) · [Frozen training implementation](../../results/ca-corpus-v1/training-source.tar.xz)

On 32 separately selected validation photos with simulated CA and exact targets, mean linear-camera PSNR was **31.23 dB for Quality, 32.07 dB for Quality plus geometric correction and 32.55 dB for the joint path**. The joint policy gained 0.48 dB on average over the geometric control and improved 21 of 32 photos. Individual differences ranged from −3.06 to +2.70 dB. The first native example still loses fine seed texture in the flower center. The second retains visible fringing on part of a high-contrast window frame. Each cell below is a 96×96 native crop at (16, 16) of its simulated sensor window, at 0 EV. The receipt records each source ID, native source crop, virtual sensor position, lens curves, CFA and noise coefficients. This component study measures the composed calibrated policy. The full427 and known/unseen camera panels do not supply measurements of this endpoint, so it has no entry on the broad PSNR chart. [All 32 results and conditioning](../../results/ca-corpus-v1/heldout.json) · [Broad-panel coverage](../../performance-history.md)

![First held-out photo with noisy Bayer interpolation, geometric control, joint reconstruction and exact RGB](../../results/ca-corpus-v1/target-1.png)
![Second held-out photo with noisy Bayer interpolation, geometric control, joint reconstruction and exact RGB](../../results/ca-corpus-v1/target-2.png)

The flower crop derives from Laitche’s public-domain photograph. The window board adapts Stephan van Helden’s photograph through cropping, simulated capture and reconstruction, and is available under CC BY-SA 4.0. [Venidium fastuosum – White](https://commons.wikimedia.org/wiki/File:Venidium_fastuosum_-_White.jpg) · [Ehemaliges Pfarrhaus](https://commons.wikimedia.org/wiki/File:D-6-74-163-119_Ehemaliges_Pfarrhaus.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Full-frame export

The public CLI also reconstructed the full 11,662×8,746 frame in 188.72 seconds on the local GB10 with other evaluations running. The dedicated ROI export took 18.33 seconds in that run. Cropping the independently exported full frame reproduces all 90 half-width passes and zero measured overshoot, undershoot or reverse slope. The maximum same-field width ratio is 47.434% from the full frame and 47.437% from the dedicated ROI. Across the entire plaque, the decoded linear-camera difference between exports is 0.68 DN16 RMS, with a maximum of 9.80 DN16. The two exports use different highlight headroom. [Full-frame receipt and measured differences](full-frame.json)

## Standing scene review

The fixed runner produced native crops for all 37 scene, region and conditioning combinations. The exact-target board uses the Commons source credits and licenses in the standing gallery. [Standing gallery and credits](../README.md) [Registered sources and replay](../../fixed-qualitative.md) · [All results and board hashes](../../results/ca-corpus-v1/fixed.json) · [Bound implementation and per-region linear hashes](../../results/ca-corpus-v1/fixed-run.json)

- The Ochanomizu platform at +2 EV retains connected coarse fence diamonds, leaf shading and a quiet sky. Green detail behind the wire and the small openings in the building bracket remain softer than in the independent ISO 100 reference. [Platform, foliage, sky and building](../../results/ca-corpus-v1/platform.png)
- On the separate cab mesh at +4 EV, both profiles retain some diagonal traces to the right of the rail. The ISO 100 reference shows many more complete crossings. The left side remains mottled, with a small bright colored speck. [Both cab regions, both profiles and both camera JPEGs](../../results/ca-corpus-v1/cab.png)
- On the IFC tower at +4 EV, the faint helipad rim and railing divisions survive best at conditioning ISO 700. Higher conditioning softens them. Compared with the dark camera JPEG, the warm windows are brighter and retain a colored rim. The tower boundary is soft with no conspicuous new band, and the four open-sky areas show no visible swirls. The joint result's shifted-grid differences are 4.35, 5.51 and 5.69 DN16 RMS, respectively, within 0.01 DN16 of Quality. [ISO 700](../../results/ca-corpus-v1/ifc-iso700.png) · [ISO 1600](../../results/ca-corpus-v1/ifc-iso1600.png) · [ISO 2500](../../results/ca-corpus-v1/ifc-iso2500.png)
- The four exact targets without simulated CA give identical Quality and calibrated Quality display pixels. Bark fissures and the Handorf clock face remain legible. Fine fur and rooftop ornament lose detail against the exact references. The plaque is now included in ordinary Fast/Quality reports as well as component reviews. [Four exact targets](../../results/ca-corpus-v1/exact-targets.png) · [Noisy plaque, Fast, Quality, calibrated Quality and Provia](../../results/ca-corpus-v1/plaque.png)

## Reproduction

Install the evaluation dependencies for the research scripts. The ordinary inference command needs the `ca` extra and the pinned Quality encoder. The trained CA component is bundled with the project.

```sh
uv sync --locked --extra eval
.venv/bin/demosaic infer input.raf plaque.tif --mode quality --joint-ca --roi 8780 3541 475 244
.venv/bin/demosaic infer input.raf quality-full.tif --mode quality
.venv/bin/python scripts/review_ca_plaque.py --quality quality-full.tif --joint plaque.tif --output .cache/plaque-review
.venv/bin/python scripts/prepare_ca_corpus.py --output .cache/ca-corpus-rebuild
.venv/bin/python scripts/train_ca_component.py --data .cache/ca-corpus-rebuild --run .cache/ca-training-rebuild
```

Each epoch shard binds its contents to the source manifest and generator. Use a fresh output directory for a changed generator. The archive above contains the exact pre-formatting training sources. [Standing scene registry and replay](../../fixed-qualitative.md)

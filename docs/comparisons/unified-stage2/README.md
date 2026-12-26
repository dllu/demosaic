# Unified Stage 2 at native resolution

Reviewed December 20, 2026. These boards compare **Unified S2** (the 24k NAFNet optical EMA), **Unified V7** (the bundled 64k DRUNet), Fast, Quality, Direct CA and Spectral CA. The [model guide](../../current-model.md) covers full-panel scores, export times and all six checkpoint hashes. The later [Detail and Directional reviews](../../nafnet-detail.md#december-22-results) and [student reviews through Compact and Bands](../../nafnet-detail.md#december-26-selective-results) use their own boards. This gallery retains its original six models.

[Stars](#union-pacific) · [Exact targets](#exact-targets) · [Fences](#ochanomizu) · [Night sky](#guangzhou-ifc) · [Additional captures](#additional-captures) · [Provenance](#provenance)

Open each PNG at 100% to compare original pixels. All RAW results within a case share sensor coordinates, white balance, color matrix, exposure gain and display curve. Camera JPEGs retain their own processing. The GFX100S photographs by Daniel Lawrence Lu and their siblings are held out of training.

The [Quality 2 review](../../results/quality2-preview/report.md) replays these cases with a fitted lens field and a correction for extreme sub-black readings. This gallery retains the original Stage 2 policy.

## Union Pacific

![Native 146 by 78 star detail with calibrated Quality, Direct CA, V7, refined S2 and Provia](stars.png)

DSCF3689, ISO 250, +2 EV. The small board starts at visible sensor (8944, 3567). The full 475×244 crop below starts at (8780, 3541). The Provia JPEG shows the same exposure with its own tone curve and geometry.

![Full Union Pacific plaque and wreath with all six models, noisy input, camera JPEG and two calibrated controls](plaque.png)

Compare the numerals and the right shield. **Unified S2** uses the embedded lens profile and leaves red and cyan traces around the white rim. **S2 · refined CA** uses the same weights with the frozen full-frame radial estimate. Its six star transitions on row 3601 have a median 10–90% width of **2.84 px** and RGB midpoint spread of **0.083 px**. **Quality + CA** applies geometric correction and measures 4.13 px. V7 also gives narrow transitions with the embedded profile. Direct CA retains shading across the stars but leaves grain in the dark background.

The refined S2 result overshoots on the bright side by 2.19% of the step on the central row and up to 5.77% across five rows. [Calibrated profiles](../../results/native-nafnet-corpus-v2-optics-024000/calibrated-star-row.png) · [Embedded profiles](../../results/native-nafnet-corpus-v2-optics-024000/embedded-plaque/star-profiles.png) · [V7 profiles](../../results/unified-frame-v7/star-profiles.png) · [Measurement details](../../results/native-nafnet-corpus-v2-optics-024000/report.md#native-inspection)

## Exact targets

![Noisy bark, six models, RawNIND and exact target](bark-iso12800.png)
![Noisy fur, six models, RawNIND and exact target](fur-iso12800.png)

The same simulated ISO 12800 observations supply every restoration. Each 160×160 center crop starts at (48, 48) and uses 0 EV. S2 recovers deep bark fissures. None of the six separates all the hairs against the green background. [Compact comparison](bark-fur.png) · [Bark by Derek Ramsey, CC BY-SA 2.5, and raccoon by Korall, CC BY 3.0](../fence-replay.md#bark-and-fur-with-exact-targets)

![Noisy Almaty rooftops, six restorations and the exact target](almaty-rooftops-iso6400.png)
![Noisy Handorf brickwork, six restorations and the exact target](handorf-facade-iso6400.png)

These 160×160 crops are from the frozen 102 MP canvas, at (286, 295) and (1067, 314), simulated ISO 6400 and +3 EV. The fine radial lines on the roof merge together. Quality keeps cleaner brick faces than S2. Almaty by Nikolai Bulykin and Handorf by Friedrich Haag, both CC BY-SA 4.0. The source photographs were averaged, cropped, mosaiced, noised, restored and displayed. All derivatives retain their source licenses. [Source records and transformations](../../results/native-corpus-100k/step100000-grain1472/readme-gallery.json)

| Displayed RGB8 PSNR (dB) | Noisy | Fast | Quality | Direct CA | Spectral CA | V7 | S2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bark | 23.58 | 29.90 | 30.06 | 26.36 | 29.99 | 29.96 | 30.17 |
| Fur | 26.03 | 33.65 | 33.94 | 32.75 | 33.89 | 33.85 | 33.91 |
| Almaty | 20.41 | 27.60 | 27.96 | 26.58 | 27.94 | 27.90 | 27.96 |
| Handorf | 18.99 | 26.12 | 27.58 | 23.97 | 27.49 | 27.33 | 26.77 |

Each score uses all displayed RGB codes in that crop against its exact target. The [427-photo evaluation](../../performance-history.md) measures a different population and protocol.

## Ochanomizu

![Platform and two cab mesh crops with both Unified models, Quality, Spectral CA and independent references](fences.png)

**Platform, DSCF3879.** At ISO 6400 and +2 EV, the 160×160 chain-link crop starts at (2240, 6000). V7 and Quality follow long diagonals cleanly. S2 retains the diamonds with uneven openings. The sky looks smooth, and the smallest leaves and building braces merge. DSCF3880 supplies the ISO 100 reference.

![Platform fence alongside darktable, RawNIND, all six checkpoints and the independently demosaiced reference](chain-link-fence-station-fit.png)

[Building](building-detail-station-fit.png) · [Foliage](foliage-station-fit.png) · [Overcast sky](overcast-sky-station-fit.png) · [Full platform review map](../../gfx-qualitative.md)

**Cab mesh, DSCF3842.** Both 160×160 crops use +4 EV. The left starts at (806, 6489) and the right at (1026, 6449). The nominal ISO 6400 boards below include the noisy exposure, darktable AMaZE with profiled wavelets, RawNIND, both camera JPEGs and DSCF3835 demosaiced with AHD.

![Left mesh, nominal ISO 6400](fine-green-mesh-left-iso6400.png)
![Right mesh, nominal ISO 6400](fine-green-mesh-right-iso6400.png)

The separate ISO 100 photographs at f/5.6 differ in aperture, exposure time and subject motion. They show wire geometry and give a reference for coherent contrast. Only the simulated observations above have exact ground truth.

| Nominal ISO 6400, contrast in the two wire directions | Left | Right |
| --- | ---: | ---: |
| Quality | 6.0% / 7.6% | 18.8% / 12.4% |
| Spectral CA | 71.3% / 66.2% | 92.6% / 90.1% |
| Unified V7 | 8.6% / 7.1% | 46.1% / 29.1% |
| Unified S2 | 17.9% / 21.6% | 31.1% / 31.4% |

S2 retains more of the left mesh than Quality. Many crossings still vanish. The nearby station fit brings back more of V7’s diagonals, especially on the left. Spectral CA gives strong repeating contrast but rounds some intersections and can [continue strands into empty areas](../spectral-support/README.md). The two S2 crops contain one detected dark speck at nominal ISO and four with the station fit. Quality has zero in both tests.

[Station fit, left](fine-green-mesh-left-station-fit.png) · [Station fit, right](fine-green-mesh-right-station-fit.png) · [Both directions, regions and profiles for all six runs](cab-contrast.json) · [Speck checks](../../results/native-nafnet-corpus-v2-optics-024000/shadow-specks/vs-80k.json) · [External methods](../fence-replay.md) · [Cab review map](../../gfx-green-mesh.md)

## Guangzhou IFC

![Rooftop helipad and open sky at ISO 700 conditioning alongside external methods](ifc-methods.png)

DSCF5964 was captured at ISO 2500. At +4 EV the outer rail and braces are easiest to see with ISO 700 conditioning. The rim fades at 1600 and 2500. There is some blue around small lamps. The camera JPEG is darker. The [README pair](night.png) uses native 256×256 portrait crops at (3728, 1712) and (5888, 3584), with the second centered in the eastern sky sample.

![Green residuals of the eastern sky, with identical amplification across methods](ifc-texture.png)

The normal sky looks mostly even. Subtracting a 12 px Gaussian blur from linear green and applying the same signed display curve reveals more fine texture in S2 than in V7 or Quality. Direct CA has larger blotches. This diagnostic amplifies residual contrast without enlarging the pixels. [External processing and display](../ifc/README.md#looking-at-the-sky)

| Native region | Low | Middle | Capture ISO |
| --- | --- | --- | --- |
| Helipad | [ISO 700](iso700-helipad.png) | [ISO 1600](iso1600-helipad.png) | [ISO 2500](iso2500-helipad.png) |
| Tower and sky | [ISO 700](iso700-tower-sky.png) | [ISO 1600](iso1600-tower-sky.png) | [ISO 2500](iso2500-tower-sky.png) |
| Edge halo | [ISO 700](iso700-halo.png) | [ISO 1600](iso1600-halo.png) | [ISO 2500](iso2500-halo.png) |
| Tile grid and 128-column shift | [ISO 700](iso700-grid-shift.png) | [ISO 1600](iso1600-grid-shift.png) | [ISO 2500](iso2500-grid-shift.png) |
| West sky | [ISO 700](iso700-open-sky-west.png) | [ISO 1600](iso1600-open-sky-west.png) | [ISO 2500](iso2500-open-sky-west.png) |
| Midwest sky | [ISO 700](iso700-open-sky-midwest.png) | [ISO 1600](iso1600-open-sky-midwest.png) | [ISO 2500](iso2500-open-sky-midwest.png) |
| East sky | [ISO 700](iso700-open-sky-east.png) | [ISO 1600](iso1600-open-sky-east.png) | [ISO 2500](iso2500-open-sky-east.png) |
| Far east sky | [ISO 700](iso700-open-sky-far-east.png) | [ISO 1600](iso1600-open-sky-far-east.png) | [ISO 2500](iso2500-open-sky-far-east.png) |

The grid boards show the original placement first, then the same ROI after shifting the tile origin. The [Stage 2 overlap tests](../../results/native-nafnet-corpus-v2-optics-024000/grid.json) found more variation at bright tower features than in [open sky](../../results/native-nafnet-corpus-v2-optics-024000/open-sky-grid.json).

## Additional captures

These replays extend the comparison beyond the 37 fixed cases. Both use the same two Unified checkpoints on CPU in FP32, with Quality for comparison. The photographs have no exact targets. The Sony fuselage seam is faintly visible at 0 EV and clips out of the +1 EV view. The white ornament light has a smaller cyan cast in Stage 2 than V7, and Quality renders that core white.

- [Leica Q2 rocks, Sony a7R II windows and GFX50R concrete](../../cross-camera-qualitative.md) · [Original display gains](camera-gains.png) · [Brighter replay](three-cameras.png) · [Camera receipt](three-cameras.json) · [Gain receipt](camera-gains.json)
- [GFX100S DSCF3929 clipped ornament lights](../clipped-lights/README.md#unified-stage-2) · [Two native crops](ornament-lights.png) · [Highlight receipt](ornament-lights.json)

## Provenance

[Gallery receipt](gallery.json) · [Fixed sensor coordinates, sources and noise profiles](../../../configs/fixed-qualitative.json) · [Replay instructions](../../fixed-qualitative.md) · [Board builder](../../../scripts/build_unified_gallery.py)

The boards reuse six recorded replays of all 37 registered cases. The receipt binds each label to the saved checkpoint, implementation, tile policy, linear array, rendered pixels, noise coefficients and display lift. Both Unified runs used CUDA FP16, 512 px tiles, 128 px overlap and batch two. The additional calibrated plaque comes from the [separate optical replay](../../results/native-nafnet-corpus-v2-optics-024000/calibrated-plaque.json). Its original `learner` label repeats the last plot label. The checkpoint, linear array, third board row and [registered detail record](../../results/native-nafnet-corpus-v2-optics-024000/calibrated-plaque-detail.json) identify S2.

All coordinates in the receipt refer to the visible unrotated sensor unless labeled as display or board coordinates. Display crops follow orientation. The [IFC baseline manifest](../ifc/baselines/manifest.json) binds the external panels.

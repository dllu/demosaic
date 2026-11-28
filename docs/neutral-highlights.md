# Recovering white highlights for exposure edits

Use `--neutral-highlights --linear-headroom auto` to reduce color casts in bright whites that will be pulled down in an edit. Corpus 100k reaches **26.54 dB** on two-stop recovery across the fixed 427 photographs, up from 25.78 with the same weights and full DINO. V120 rises from 25.13 to 25.96 dB. The original full-color reconstruction remains preferable for some genuinely colored lights and skies. [TIFF setup](usage.md) · [DNG export](dng-export.md) · [Scores and paired intervals](results/neutral-highlights-v1/scores.json)

With this edit active on 64 larger held-out photos, switching from 512 to 1152-pixel tiles gains another 0.169 dB for V120 and 0.178 dB for Corpus. [Tile geometry comparison](gb10-tile-geometry.md#photo-quality)

## How the edit works

Each complete 2×2 Bayer cell gets a weight from its lowest sensor sample. The weight starts at zero at 0.96 sensor white and reaches one at 0.995. Bilinear interpolation places that weight at each pixel center. The restored linear RGB, after white balance and the camera matrix, supplies a second weight. All three display channels must exceed reference white. The weight rises continuously through the next one eighth of a stop.

The product of the weights moves the camera-linear pixel up to halfway toward a calibrated neutral with the brightness of its strongest linear display channel. The stage runs once after overlap blending. It reuses the model output and camera calibration. Nominal display already clips these channels to white. A lower display exposure reveals the change. It can erase genuine color in areas where all sensor channels have clipped. [Implementation](../src/demosaic/highlights.py)

## Photo and camera measurements

All scores below are source-weighted PSNR in dB against the original scene before synthetic overexposure, displayed at the matching negative exposure. Each arrow compares full DINO to the same prediction plus the edit. Both EMA checkpoints used cached FP16 TensorRT engines, full depth, one view and the fused variance-transform inverse. The fixed panel uses four Bayer orders per source. The adjacent 512-pixel tiles use 64 pixels of overlap and include RGB16 auto-headroom encoding and decoding.

| Panel | V120 Small | Corpus 100k |
| --- | ---: | ---: |
| 427 fixed photos, ×4 exposure | 25.126 → 25.955 | 25.775 → 26.542 |
| 256 photos with simulated camera responses, ×2 | 34.672 → 34.769 | 35.053 → 35.171 |
| 256 photos with simulated camera responses, ×4 | 25.305 → 25.994 | 25.803 → 26.489 |
| 192 overlapping canvases, ×4 | 23.916 → 24.858 | 24.322 → 25.294 |
| Center of their blend band, ×4 | 24.621 → 25.497 | 25.066 → 25.947 |

On the 192 two-tile photographs the gains were **0.942 dB** for V120 (95% paired source-bootstrap interval 0.776 to 1.125) and **0.971 dB** for Corpus (0.799 to 1.157). Corpus gained more than 0.001 dB on 185 and lost more than 0.001 dB on 4. Its worst loss was 2.56 dB. The mean nominal-display change after TIFF rounding was -0.00002 dB. [Distributions, extrema and counts](results/neutral-highlights-v1/scores.json)

We checked all 3,162 canonical input batches per checkpoint. For a batch with no complete Bayer cell above the activation threshold, the correction is identically zero and we used its hash-bound compiled baseline. For every other batch we ran the network, reproduced its baseline scores and evaluated the edited output. The ordinary seven-condition means stay at 37.04002 and 37.24729 dB. Measured-CFA scores match the baseline for all 72 known and 90 unseen observations. These are inference comparisons of existing checkpoints. [Canonical measurements and source hashes](results/neutral-highlights-v1/publication.json)

## Fresh exposure and noise check

The initial 96 validation photographs favored half-strength neutralization over a full-strength edit. Darkening the DINO preview had mixed results, and fitting unclipped Bayer residuals alone reduced recovery. A first version with a hard display-white threshold could disagree by 0.968 in camera-linear units on one V120 pixel because of FP32 rounding. The final continuous transition reduced the largest implementation difference across the replay of 256 photos at three exposures to 9.8e-06. We fixed the transition before selecting 192 further source-disjoint 512×512 photos from the test split. Each photo was evaluated under all four conditions. The exclusions cover training IDs and pixel hashes and all prior development and wide transfer cohorts. [Frozen rule and fresh sources](results/neutral-highlights-v1/smooth-lock.json)

| Fresh 192 photos | V120 Small | Corpus 100k |
| --- | ---: | ---: |
| Nominal exposure, ADC only | 37.775 → 37.775 | 38.402 → 38.402 |
| ×2, ISO100 | 34.537 → 34.668 | 34.996 → 35.101 |
| ×4, ISO400 | 23.998 → 24.890 | 24.513 → 25.442 |
| ×4, ISO6400 | 24.248 → 25.096 | 24.697 → 25.577 |

The ×4 ISO400 and ISO6400 draws use shot/read `0.00008/2.56e−8` and `0.00128/6.5536e−6`. The ×2 ISO100 draw uses `0.00002/1.6e−9`, and nominal ADC-only uses zero shot/read. Cameras, Bayer orders, source crops, noise seeds and per-photo scores are bound in the [evaluation archive](results/neutral-highlights-v1/evidence.tar.xz).

A separate [partial-clipping edit](partial-clipping.md) uses the proportion of saturated sites within each Bayer phase. It targets low-noise flat highlights and can also change tinted backgrounds.

## Native exposure edits

All triplets show noisy Malvar, the restored auto-scaled 16-bit output, and exact pre-clipping GT. The shared scene exposure is ×4, shot/read `0.00008/2.56e−8`, black fraction 0.03 and display ×0.25. Pixels are native and use identical coordinates and color transforms across methods. Examples show the largest full-canvas gain or loss per checkpoint on the overlapping panel. Inside each canvas the ROI maximizes the corresponding signed local error change. V120 EMA SHA256 `a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`. Corpus 100k EMA SHA256 `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. [Per-crop CFA, camera, scale and source provenance](results/neutral-highlights-v1/native.json)

**Gabriel on a balance bike, V120 Small.** The white stripes lose much of their pink cast. Small pink flecks remain along some stripe boundaries. The full-canvas recovery score moved from 21.33 to 27.15 dB. The RGGB source canvas is `[40, 524, 960, 512]` and its native ROI is `[472, 208, 160, 160]`. Jules Verne Times Two, CC BY-SA 4.0. [Source photograph](https://commons.wikimedia.org/wiki/File:Gabriel_on_a_balance_bike_waiting_at_a_traffic_light,_Duque_de_%C3%81vila_Avenue,_Lisbon,_Portugal_julesvernex2-2.jpg) · [Full DINO beside the edit](images/neutral-highlights-v1/v120-gain.png)

![Noisy Malvar, V120 Small with neutral highlights, exact pre-clipping target](images/neutral-highlights-v1/v120-gain-triplet.png)

**Volva volva, Corpus 100k.** The shell becomes paler and closer to the reference. Fine surface ridges remain missing. The full-canvas recovery score moved from 23.02 to 29.20 dB. The BGGR source canvas is `[164, 494, 960, 512]` and its native ROI is `[432, 40, 160, 160]`. H. Zell, CC BY-SA 3.0. [Source photograph](https://commons.wikimedia.org/wiki/File:Volva_volva_01.JPG) · [Full DINO beside the edit](images/neutral-highlights-v1/corpus-gain.png)

![Noisy Malvar, Corpus 100k with neutral highlights, exact pre-clipping target](images/neutral-highlights-v1/corpus-gain-triplet.png)

**Marabou stork, Corpus 100k.** The sky in this crop should be blue. Moving the highlight toward neutral makes it grayer. The full-canvas recovery score moved from 18.91 to 16.36 dB. The GBRG source canvas is `[8, 68, 960, 512]` and its native ROI is `[8, 24, 160, 160]`. Bernard Gagnon, CC BY-SA 4.0. [Source photograph](https://commons.wikimedia.org/wiki/File:Marabou_stork_in_Chobe_National_Park_01.jpg) · [Full DINO beside the edit](images/neutral-highlights-v1/corpus-loss.png)

![Noisy Malvar, Corpus 100k with neutral highlights, exact pre-clipping target](images/neutral-highlights-v1/corpus-loss-triplet.png)


## Standing GFX comparisons

On DSCF3879 (ISO6400, shot/read `0.00128/6.5536e−6`), the highest-change 160×160 region in our fixed-grid scan is at `[2720, 1760, 160, 160]` for both checkpoints. At display ×0.25 the illuminated sign retains a blue cast. The adjusted letters are slightly paler, and neither version resolves the blurred type. This crop has no exact reference. [V120 sign](images/neutral-highlights-v1/v120-platform-highlight.png) · [Corpus sign](images/neutral-highlights-v1/corpus-platform-highlight.png)

In the sky, building, foliage and chain-link ROIs at display ×4, the largest difference after revised automatic TIFF scaling was 1 displayed code for V120 and 2 for Corpus. Sky stayed smooth, foliage merged and coarse fence lines remained visible. All four left/right cab views at ×16 matched the previous display pixels under both noise profiles. Nominal-profile crossings still disappear, with more diagonal structure on the right under the transferred profile. The separate ISO100 AHD captures have different aperture, shutter time and moving subjects. Both cab-camera JPEGs are shown. [V120 main](images/neutral-highlights-v1/v120-main.png) · [Corpus main](images/neutral-highlights-v1/corpus-main.png) · [V120 cab mesh](images/neutral-highlights-v1/v120-mesh.png) · [Corpus cab mesh](images/neutral-highlights-v1/corpus-mesh.png)

## Full-frame cost and editable exports

Six timings on the same blended 101.996 MP camera-linear output measured a median **0.234 s for V120** and **0.235 s for Corpus** for the CPU edit alone. The inputs and output storage were ready before each timer. Independently applying the edit reproduced every RGB16 code in both complete CLI TIFFs. The two checkpoints selected 74,957 and 75,622 pixels respectively. [Timing passes, source and both frame hashes](results/neutral-highlights-v1/native.json)

The darktable batch exporter produced the full 102 MP DSCF3842 DNG and JPEG with and without the option. Both used the same RAW, XMP, Corpus checkpoint and camera profile. The verified DNG scale moved from 2.5386 to 2.9416. Reapplying the edit to the decoded prior DNG agreed with the edited DNG to 1.7e-05 camera-linear RMS, including quantization. The embedded XMP matched its sidecar in both exports. [DNG and JPEG verification](results/neutral-highlights-v1/exports.json)

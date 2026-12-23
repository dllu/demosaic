# Quality 2 and the 24k detail checkpoint

Reviewed December 20, 2026. **Keep the training schedule.** The two most visible problems have different causes. The cab spots respond to how the pipeline treats very negative detector readings. The color rims on the plaque respond to how it estimates the lens field. Both corrections work with the completed Stage 2 EMA. More training with the same lens table has made little difference to alignment so far.

**Quality 2** is the [local CLI default when installed](../../usage.md#standalone-joint-restoration). It adds both corrections to Stage 2. **Detail 24k** is an intermediate EMA from the ongoing 72k run. This review covers all 37 fixed cases for the original Stage 2 and Quality 2, plus the plaque, both cab regions under both noise profiles, bark and fur for Detail 24k. The calibrated detail replay covers the plaque and cab. The [443 MiB Stage 2 EMA](../../current-model.md#checkpoints) remains a separate file.

A separate [default CLI check](automatic-noise.json) supplied only the two camera inputs, output names and sensor ROIs. On the cab the flat-patch intensity range was too narrow, so the CLI used nominal ISO 6400. Both 160×160 crops had zero flagged spots. The plaque fit estimated the registered noise coefficients, giving 2.829 px width and 0.092 px spread. These checks use decoded linear TIFF16 with the saved headroom restored. The measurements below use unquantized outputs.

**December 22 follow-up.** The [photo and camera chart](../../performance-history.md) now includes the completed [Detail 72k and Directional 24k runs](../../nafnet-detail.md#december-22-results). Quality 2’s revised inference policy and the intermediate 24k Detail checkpoint still lack separate full-panel scores. The [Leica, Sony and GFX50R gallery](../../cross-camera-qualitative.md) covers the earlier policies.

## Color alignment

GFX100S DSCF3689, ISO 250, +2 EV. The registered 475×244 crop starts at (8780, 3541). The Provia JPEG has its own rendering. Inspect the numerals, shields and white plaque outline as well as the stars.

![Matched plaque with camera reference, original and corrected Stage 2, detail with both lens policies and release controls](plaque.png)

| CPU FP32, same tile grid | Median width, px | RGB spread, px | Bright overshoot on row 60 | Worst over five rows |
| --- | ---: | ---: | ---: | ---: |
| Stage 2, embedded | 2.79 | 0.500 | 2.88% | 5.18% |
| Quality 2 | 2.83 | 0.092 | 2.29% | 5.77% |
| Detail 24k, embedded | 2.80 | 0.502 | 3.15% | 5.55% |
| Detail 24k, validated | 2.83 | 0.093 | 2.48% | 5.48% |

The six edges on row 60 (sensor row 3601) measure 10–90% width across RGB and the distance between the earliest and latest 50% crossings at each edge. Rows 58, 59, 61 and 62 check ringing. The plaque profile has zero read variance, so sensor correction is inactive. Quality 2 accepted both fitted colors and reproduced the plain refined Stage 2 linear crop exactly. The new fit reduces red and cyan borders while retaining the shading. Residual red/green and blue/green displacement magnitudes across the whole plaque fall from 0.394 / 0.257 to 0.053 / 0.059 px. **Bright ringing remains**, especially on neighboring rows. [Profiles and independent registration by region](review.json)

The original [GPU Stage 2 review](../native-nafnet-corpus-v2-optics-024000/report.md) measured 2.84 px width and 0.083 px spread with its frozen refined field. The [calibrated V7 DRUNet](../../comparisons/unified-frame/full-sensor-registration.md) still has narrower transitions and less central overshoot. Stage 2 leads V7 in the three [broad PSNR comparisons](../../current-model.md#photo-and-camera-evidence).

### Testing the lens fit

For each color, `validated` estimates offsets on other quadrants of the sensor and predicts the held-out offsets. Patches crossing an axis stay out of validation. The final full-frame fit needs at least 24 usable samples in at least three quadrants, a prediction for every eligible sample and a reduction greater than 10% in median absolute error. Otherwise the color keeps its original table. If neither color qualifies, the ordinary embedded or blind path remains active. The plaque had 219 red and 215 blue samples. Median errors fell from 0.411 to 0.092 and 0.374 to 0.159 px respectively.

The following control uses known simulated optics on the [80 registered validation photos](../unified-radial-registration/synthetic-fields.json). Each condition has 16 sources. The same CPU noise draw, exposure, scene, Bayer phases and optical coefficients feed both fits. For each color, compute RMS displacement error over 33 equally spaced normalized radii, then average over the two colors and sources. These are lens-field errors in pixels. They do not measure restored-image PSNR.

| Lens information | Supplied | Refined | Validated | Better / unchanged / worse vs supplied |
| --- | ---: | ---: | ---: | ---: |
| Both colors within 10% | 0.043 | 0.071 | 0.043 | 6 / 6 / 4 |
| Missing blue | 0.393 | 0.195 | 0.203 | 11 / 3 / 2 |
| Missing red | 0.410 | 0.171 | 0.217 | 14 / 2 / 0 |
| Missing both | 0.921 | 0.204 | 0.271 | 12 / 4 / 0 |
| Biased table, ideal lens | 0.799 | 0.243 | 0.413 | 13 / 3 / 0 |

The conservative fit protects a good table on average. Four close-table exposures still regressed. For a trusted table, `--ca-prior embedded` skips fitting. With missing or badly biased data, the less conservative `--ca-prior refined` often recovers more of the displacement. [Per-photo results](fields.json) · [Simulator](../../../scripts/check_validated_ca.py)

## Dark spots and mesh

DSCF3842, ISO 6400, +4 EV. Native 160×160 left (806, 6489) and right (1026, 6449). The spot test counts connected regions where displayed green is more than 35 codes below its 5×5 median. The **Sensor only** column uses the original lens table and the exact Stage 2 weights with just the training-data read-noise correction. Both detail columns already have the sensor correction.

![Two regions and both noise settings, comparing the individual corrections and continued training](cab.png)

On CPU the original Stage 2 has **one nominal and three station-fit** detections. The [original GPU replay](../native-nafnet-corpus-v2-optics-024000/shadow-specks/cab-specks.json) had one and four. Sensor only, Quality 2 and both detail replays have **zero in both profiles**. The threshold is display- and precision-sensitive. Bright colored points remain, including one in the lower half of the left crop. The result does not establish zero artifacts across a whole frame.

At (886, 6499) the measured code is 10.26 nominal read-noise standard deviations below black. The [earlier input intervention](../native-nafnet-corpus-v2-optics-024000/shadow-specks/cab-specks.json) already localized the problem to extreme negative samples. A [training-only fit](../unified-native-sensor-v10/training-tail-calibration.json) gives an outlier prior of 0.000753 and scale of 2.998. The correction mixes an unlikely negative sample toward the median of the four nearest same-phase neighbors before both the learned network and its direct measurement path. It leaves all nonnegative samples and zero-read observations intact. Clipping decisions use the original codes. [Exact sites and displayed green values](review.json)

| Profile and region | Stage 2 | Sensor only | Quality 2 | Detail 24k | Detail 24k + fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| ISO 6400, left | 17.9 / 21.6 | 17.8 / 22.2 | 17.1 / 20.8 | 18.9 / 24.5 | 18.1 / 22.7 |
| ISO 6400, right | 31.1 / 31.4 | 31.5 / 33.4 | 31.2 / 32.4 | 34.0 / 37.4 | 33.7 / 36.1 |
| Station, left | 19.4 / 22.9 | 20.0 / 23.1 | 19.5 / 22.0 | 23.5 / 27.1 | 22.5 / 25.5 |
| Station, right | 29.0 / 30.9 | 29.8 / 33.3 | 29.6 / 32.3 | 33.3 / 37.0 | 32.9 / 35.9 |

Each pair is coherent contrast in percent for two wire directions relative to DSCF3835. The [frequency and window checks](cab-contrast.json) use registration fixed by the input and reference. Detail training improves all eight measurements against Stage 2 with embedded calibration. The lens fit gives up some contrast, particularly on the left. There are still missing crossings and rounded openings. It would be easy to mistake more contrast for accurate wiring.

![Cab regions with both camera JPEGs and independent AHD reference](cab-references.png)

The main platform scene uses DSCF3879 ISO 6400 with station conditioning at +2 EV. Both models retain the large diamonds. A bright point remains near the lower fence edge. The sky is smooth, but the thin braces and leaf tips blur together. The independent DSCF3880 and DSCF3835 ISO 100 f/5.6 exposures differ in aperture, shutter time and moving subjects. They and the camera JPEGs serve as qualitative references only.

![Platform fence, building, foliage and overcast sky at native scale](platform.png)

## Exact targets

![Native noisy, Quality 2 and exact targets for bark and fur](bark-fur.png)

Bark and fur are the fixed RGGB ISO 12800 observations at (48, 48), 160×160, 0 EV. Stage 2 to Quality 2 displayed RGB8 PSNR changes from 30.1737 to 30.1738 dB on bark and 33.9062 to 33.9071 dB on fur. The main bark cracks stay distinct and fine hairs still merge. The same check on the simulated ISO 6400 sheet at +3 EV gives 27.9617 to 27.9617 dB on the Almaty roof at (286, 295) and 26.7687 to 26.7712 dB on the Handorf façade at (1067, 314). Roof ornament spokes and the thinnest brick joints remain soft.

![All exact targets and the available controls](targets.png)

[Sources and licenses](../../comparisons/unified-stage2/README.md#exact-targets) include bark by Derek Ramsey (CC BY-SA 2.5), raccoon by Korall (CC BY 3.0), Almaty by Nikolai Bulykin and Handorf by Friedrich Haag (CC BY-SA 4.0).

## Night sky and highlights

DSCF5964, ISO 2500, +4 EV. The 256×256 helipad crop starts at (9694, 3728) before rotation. The three conditioning levels use the same RAW, camera JPEG and display exposure.

| Conditioning | Helipad, tower edge, halo and shifted grid | Open sky and matched green residuals |
| --- | --- | --- |
| ISO 700 | [Tower](ifc-iso700.png) | [Four sky patches](sky-iso700.png) |
| ISO 1600 | [Tower](ifc-iso1600.png) | [Four sky patches](sky-iso1600.png) |
| ISO 2500 | [Tower](ifc-iso2500.png) | [Four sky patches](sky-iso2500.png) |

The helipad rim and braces are easiest to see at 700. They soften at 1600 and 2500. Both reconstructions show a faint glow along the tower and blue traces at small lamps. I see grain and isolated points in the sky at 700. The residual views amplify some directional texture, without an obvious large swirl or repeating tile pattern at the shared +4 EV display. The JPEG is much darker.

Across four full 512×512 sky regions at 700, the largest downward green deviation from a 5×5 median falls from 24 to 5 codes. The largest upward deviation changes from 18 to 19 codes. Neither method crosses the cab detector’s 35-code cutoff on these sky regions. Each sky board shows a native 256×256 center and the same high-pass display of linear green on both methods. Shifting the sensor tile grid by 128 columns gives RMS differences of 0.440, 0.586 and 0.762 DN16 in the Quality 2 sky probe at 700, 1600 and 2500. Stage 2 measures 0.440, 0.586 and 0.763. Mean linear green in the halo region changes by less than 0.01 DN16 at each setting. [Rim, halo, sky and tile measurements](review.json)

The separate DSCF3929 ornament control uses the registered 278×310 rectangle at (5845, 5844), ISO 640, 0 EV. An optional `--clipped-lights` pass lifts weak channels in compact jointly clipped lights. At (6032, 6045) the core changes from (219, 255, 255) to (255, 255, 255). The blue control at (5948, 6082) stays (0, 0, 255). Neither export has an all-black preview pixel in this rectangle. The true hue of a fully clipped source is unknown. This option is off by default and separate from lens alignment. [Export provenance](lights.json) · [Original study](../../comparisons/clipped-lights/README.md)

![Quality 2 with and without the clipped lights option and the registered camera JPEG](lights.png)

## Training decision

Leave the [72k detail run and queued 24k directional stage](../../nafnet-detail.md) intact. The detail phase trains the trunk with the inherited optical head frozen. The 24k check shows the detector fix works without training and the unchanged lens prior still leaves color fringes. The next phase already trains both optical heads on perturbed offsets, a projected detector loss and excess edge excursions. That gives it a chance to reduce ringing. It cannot guarantee a correct lens table.

At the next endpoints compare embedded and validated fields on the same grid, including the plaque, both fences and IFC. If overshoot remains, test the local optical residual against zero and partial gain on independent synthetic edges, gaps and legitimately colored lines, then check width, channel alignment and absolute overshoot together. Keep these real captures and their siblings excluded from training. A blanket desaturation or median filter could erase true point lights, wire ends and lettering.

## Reproduction

[Fixed sources, ROIs, conditioning and references](../../../configs/fixed-qualitative.json) · [Review receipt and per-panel pixels](review.json) · [24k detail checkpoint receipt](nafnet-detail-024000.json) · [Training recipe](detail-recipe.json)

- Stage 2 and Quality 2 use EMA `36fd164291490f62a4ec40cfef9bd8be32599b8e46761066fdec4fdca1ef8853`. [Parent and original training record](../native-nafnet-corpus-v2-optics-024000/report.md).
- Detail 24k uses EMA `73bdc713d4444716d698386b27c27dc707fa27c53b7da9013ab58f5e5d996437`, 768,000 examples in 54,580.39 active training seconds. Training is incomplete.
- CPU FP32, 512-pixel sensor tiles, 128 overlap, batch size two. The separate Fast and Quality controls use their [original registered policies](../../comparisons/unified-stage2/README.md#provenance). Every row retains native coordinates and one display transform across RAW methods. The JPEGs retain their camera rendering.

From a research checkout with the [fixed cache](../../fixed-qualitative.md), run the following on a machine where these labels are unused. The labels identify the inputs to the report builder. Preserve existing runs.

```sh
source scripts/env.sh
export PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES=""
s2=.cache/unified-v11/nafnet-corpus-v2-optics/nafnet-corpus-v2-optics-024000.safetensors
detail=.cache/unified-v11/nafnet-detail/nafnet-detail-024000.safetensors
render_case() {
    label=$1
    shift
    .venv/bin/python scripts/fixed_qualitative.py render --label "fringe-$label-cpu" "$@"
}
for label in s2 detail24; do
    ck=$s2
    if [ "$label" = detail24 ]; then ck=$detail; fi
    render_case "$label" --mode unified --checkpoint "$ck" --scene plaque --scene cab --scene bark --scene fur
    render_case "$label-refined" --mode unified --checkpoint "$ck" --ca-prior refined --scene plaque
done
render_case s2-more --mode unified --checkpoint "$s2" --scene platform --scene commons-sheet --scene ifc
render_case control --mode quality2 --checkpoint "$s2" --ca-prior embedded --scene cab
render_case q2 --mode quality2 --checkpoint "$s2"
render_case detail24-validated --mode unified --checkpoint "$detail" --ca-prior validated --scene plaque --scene cab
out=docs/results/quality2-preview
.venv/bin/python scripts/check_validated_ca.py "$out/fields.json"
.venv/bin/python scripts/score_cab_contrast.py --spatial-checks --output "$out/cab-contrast.json" \
    --run fringe-s2-cpu --run fringe-control-cpu --run fringe-q2-cpu \
    --run fringe-detail24-cpu --run fringe-detail24-validated-cpu
.venv/bin/python scripts/report_quality2.py
```

To include the ornament board, add `--lights-dir DIRECTORY` to the report command. Use the `confirmed.tiff` and `clipped.tiff` exports with their JSON sidecars and `-preview.tiff` previews. [The two sidecars](lights.json) specify the source, coefficients and ROI. Only the second export needs `--clipped-lights`. For example, with the local weights installed and the two cached camera tests available, the following commands reproduce the additional CLI exports.

```sh
d=.cache/quality2-cli-review
mkdir -p "$d"
.venv/bin/demosaic infer .cache/fixed-qualitative/sources/*DSCF3842*.raf "$d/auto-cab.tiff" --roi 806 6449 380 200
.venv/bin/demosaic infer .cache/fixed-qualitative/sources/*DSCF3689*.raf "$d/auto-plaque.tiff" --roi 8780 3541 475 244
render_ornament() {
    name=$1
    shift
    .venv/bin/demosaic infer .cache/ornament-3929/*DSCF3929*.raf "$d/$name.tiff" \
        --preview "$d/$name-preview.tiff" --roi 5845 5844 278 310 \
        --shot 0.00013738931831789886 --read 1.938866950637918e-08 "$@"
}
render_ornament confirmed
render_ornament clipped --clipped-lights
.venv/bin/python scripts/report_quality2.py --lights-dir "$d"
```

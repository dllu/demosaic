# Recovering weak fence wires in a native Corpus export

The [completed 100k native export](native-corpus-budget.md) includes fresh 100–102 MP timings, matched photo scores and native crop reviews for the trained endpoint. The measurements below retain their original checkpoint labels.

On the 50k native Corpus checkpoint, `--mesh-carriers` recovers both wire directions in parts of the GFX100S cab that the neural output renders as broad green patches. In 24 new exact-target fields the weaker strand’s signed contrast rose from **1.83% to 25.63%**. Its error inside deliberately missing sections rose from **0.27 to 1.54 linear 16-bit codes**. Use the option when there is repeating mesh to recover. Fine engraving, foliage and other nonperiodic structures still depend on the network. [Independent measurements](results/native-corpus-100k/step050000-mesh/independent/measurements.json) · [Training and photo comparisons](native-corpus-100k.md#update-50000)

The implementation ranks 160×160 native cells by whether diagonal frequencies in the local green Bayer samples recur in the surrounding four cells. Four independent 128-pixel exterior regions must support a pair of frequencies. It tests up to 128 first choices and 128 neighbors of verified cells, then refines at most 32 cells across the full sensor. The CPU search runs during native neural inference. Each delivered cell uses the existing reciprocal green-lattice fit and a 512-pixel exterior phase estimate. A shorter, six-sensor-pixel check on measured local amplitude reduces continuation across gaps. The RAW alone determines where to attempt the fit. The same selection applies to an ROI export. [Cell selection and restoration](../src/demosaic/bounded_mesh.py) · [Local amplitude and exterior phase](../src/demosaic/scene_carrier.py)

## Matched measurements

Both arms used nine-block native 50k EMA `6886307318648abfd8cec31fc0b225f740fa12c6df6ebde16e53f67552f17014`, 1152/64 tiles, mixed output, flat shading, tapered overlap, preview limit 16 and residual grain suppression.

| Exact input | Native with grain suppression | With wire fit |
| --- | ---: | ---: |
| 32 photographs in a 102 MP frame | 30.881 dB | 30.881 dB |
| 32 meshes with a true circular interruption | 44.202 dB | 45.652 dB |
| Signed weak-strand recovery on those meshes | 0.93% | 23.69% |
| Intact weak-strand error | 28.27 DN16 | 21.76 DN16 |
| Error inside the interrupted part | 0.27 DN16 | 1.82 DN16 |

The matched predictions scored identically on the 32 isolated photographs, 32 flat walls and 32 clouds. Among 16 development meshes, the short local check lowered gap error from 1.57 to 1.25 DN16 and signed recovery from 27.86% to 24.29%. The cell-selection and guard choices used these development cases and the standing cab. [Matched results, intervals and rendered-pixel differences](results/native-corpus-100k/step050000-mesh/comparison.json) · [Development procedures and controls](results/native-corpus-100k/step050000-mesh/procedures.tar.xz)

The separate 48-field verification varied frequency, phase, camera transform, noise seed and noise level from ISO3200 to ISO12800. On the 24 two-wire fields PSNR rose from 43.91 to 48.49 dB. On eight fields where both strands ended at a strip, signed weak response rose from 1.72% to 17.27% and gap error from 0.14 to 0.33 DN16. The eight smooth fields and eight single-wire controls gave identical PSNR in the two arms. The weaker direction remains incomplete and its measured energy inside a true gap increases. [All targets, source recipes, scores and selections](results/native-corpus-100k/step050000-mesh/independent/measurements.json)

The following 160×160 triplets show noisy Malvar, the native 50k EMA with wire fit, and exact synthetic camera RGB under a common ×4 display exposure (capture ×0.25). The first is verification field 0, BGGR, ROI [321, 312, 160, 160], shot/read 0.00064/1.6384e−6. The second is field 1, GBRG, ROI [283, 305, 160, 160], shot/read 0.00128/6.5536e−6. Lifted diagonals are visible inside both crops. Where the weaker strand fades, the true crossings are more regular than the restoration.

![Noisy field 0, native 50k with bounded wire fitting and exact target](results/native-corpus-100k/step050000-mesh/independent/00-two-wire-triplet.png)

![Noisy field 1, native 50k with bounded wire fitting and exact target](results/native-corpus-100k/step050000-mesh/independent/01-two-wire-triplet.png)

## Real captures and runtime

The fitter selected 11 cells out of the full cab frame under each noise prior. Three adjusted cells intersect each 160×160 cab ROI. On the right both directions return and the light horizontal rail remains partly legible. The grid weakens toward the lower right and sometimes continues into the rail. The upper left remains largely smooth. The ISO100 AHD and both camera JPEGs are independent qualitative references. The four platform panels and six Q2, Sony and GFX50R crops had identical displayed pixels with and without the fit. Different subjects elsewhere in these frames may change. [Both sides, both priors and ten additional camera crops](results/native-corpus-100k/step050000-mesh/native.json) · [Right cab with JPEG references](results/native-corpus-100k/step050000-mesh/images/mesh-profile3879-fine-green-mesh-right.png)

With the full retrain sharing the GB10, a fresh 102 MP export took 13.91 s on the cab and 13.89 s on the platform. Each odd-origin 161×157 ROI reproduced all 75,831 TIFF channel codes, including a cab window with three active cells. The endpoint report covers isolated-device timing. To run this option, install the project's eval extra and add `--mesh-carriers` to the native mixed-precision export command. [Fresh CLI commands and timing](results/native-corpus-100k/step050000-mesh/shared-timing.json) · [Full-frame and ROI TIFF hashes](results/native-corpus-100k/step050000-mesh/roi.json)

At 50k, changing only the tile/overlap to 1472/16 gave 30.895 dB on the same 102 MP sheet. The GFX100S needs 48 native tiles with this grid, versus 88 at 1152/64. On the independent 18-photo sheets the change averaged +0.032 dB at ISO100 (5/18 improved), −0.025 dB at ISO6400, −0.006 dB underexposed three stops, and −0.043 dB at +2 EV. The largest individual highlight loss was 0.239 dB. Both geometries retained roughly 23.69% signed weak contrast on the 32 locked meshes. The right-cab strands and remaining gaps appear in both. [Full-frame photo scores](results/native-corpus-100k/step050000-mesh1472/sheet.json) · [Standing camera comparisons and material tests](results/native-corpus-100k/step050000-mesh1472/native.json) · [Independent ordinary exposures](results/native-corpus-100k/step050000-mesh1472/independent/iso6400.json) · [Highlight exposures](results/native-corpus-100k/step050000-mesh1472/independent/highlight.json)

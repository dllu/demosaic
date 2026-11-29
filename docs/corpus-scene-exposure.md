# Can an exposure change inside Corpus 100k recover dark detail?

Changing the input gain had little effect on the cab. On 32 photographs simulated three stops underexposed, doubling the input improved rendered PSNR by 0.0060 dB. Choosing a gain from distant RAW patches lost 0.0042 dB. The nominal cab still shows scattered diagonals and a cyan point on the left. The sky stays smooth, the building wires and coarse fence remain visible, and foliage remains soft. The subsequent [scene-detail experiment](scene-detail.md) uses the surrounding measurements for spatial structure.

## Fixed observations and model

The Corpus 100k EMA SHA256 is `87b96f3c487b9edaf1c477742b6c38f2a82cc6b20a94716d51cc8cf46a17a760`. Each arm sees the same noisy native 256-pixel query. Multiplying RAW by a gain (g) scales the shot coefficient by (g) and the read variance by (g^2). After the FP16 CUDA forward, divide the camera-linear RGB output by (g). There is one exposure and one draw of sensor noise. The network's internal high-intensity handling can still differ at ordinary exposure.

The input-only fit evaluates unit, half and double gain. Each physical phase withholds one sample in every 4×4 packed block, outside an eight-packed-pixel border. Four same-phase neighbors fill each hole. Choose a convex mixture in quarter steps that minimizes squared held-site error, divided by the squared sum of the unit-gain prediction and a black floor of 1/256. The distant fit uses four disjoint 256-pixel windows spread across the scene canvas. The local control uses the query alone. Both rerun the chosen mixture on the intact query. Interpolation and parameter selection on masked samples can favor a different estimator than final RGB error.

| ISO6400 photo mean | Corpus | Half gain | Double gain | Distant fit | Local fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| −3 EV, rendered at ×8, dB | 32.86138 | 32.85259 | 32.86735 | 32.85715 | 32.85468 |
| −3 EV, mean absolute luma error, stops | .14583 | .14596 | .14578 | .14590 | .14593 |
| Original exposure, rendered at ×1, dB | 37.57265 | 37.56898 | 37.56474 | 37.56548 | 37.55523 |

The distant fit chose half gain outright in 17 of 32 dark cases and 24 of 32 ordinary cases. The paired photo-bootstrap interval for its dark PSNR difference was −0.00746 to −0.00152 dB. Each score uses the central 224 pixels. Stop error uses scene-linear display luminance with a 1/4096 floor. These are inference experiments on an existing checkpoint. No neural weights were updated. [Per-photo recipes, source hashes, choices and scores](results/scene-exposure-v1/photo.json)

## Exact-target and standing native crops

These first two test photos use BGGR, shot/read .00128/6.5536e−6, scene exposure 1/8 and display ×8. Both show the unchanged native 160-pixel crop at [48,48] within the central query [672,448,256,256]. The 1600×1152 canvases start at [156,30] and [278,224] respectively. The train window loses minor surface marks and the leaf retains its outline but loses its surface texture. [Railway by mattbuck, CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Redcar_East_railway_station_MMB_02_142066.jpg) · [Foliage by Екатерина Борисова, CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Горелово,_улица_Мира_01.jpg)

![Noisy railway, exterior exposure fit and exact target](images/scene-exposure-v1/triplet-0.png)

![Noisy foliage, exterior exposure fit and exact target](images/scene-exposure-v1/triplet-1.png)

All eight standing views use fixed native coordinates and matched color transforms. DSCF3879 uses the nominal prior and display ×4. The DSCF3842 left and right crops use ×16 under both the nominal and transferred priors. The method chose half gain for all three scene/profile pairs. DSCF3880 and DSCF3835 ISO100 AHD and both cab camera JPEGs are qualitative references with different exposure, aperture and subject motion. [Native boards](images/scene-exposure-v1) · [Source, ROI, profiles and reference bindings](results/scene-exposure-v1/gfx.json)

## What the training corpus contains

A reproducible hash sample of 80 out of the 90,778 ordinary training photos contained 36 primarily built environments, 11 organisms, 8 transport subjects, 7 landscapes or water views, 7 people/sport/performance scenes and 11 objects, artworks or other subjects. Two transport images primarily showed a road car or its badge. A visual review of the source thumbnails and titles assigned one main subject per photo. The sample describes source selection; tile content and mixture weights can differ. [Source IDs, classification and sampling rule](results/scene-exposure-v1/ordinary-subject-sample.json)

The project already has 22 screened, low-clipping private GFX100S captures selected using edit sidecars and visual review. Their binned RAWs are available for opt-in training. The two experiments here use evaluation-only GFX scenes and held-out Commons, with no new data admission. [Private RAW selection, family checks and permissions](personal-native-quarantine.md)

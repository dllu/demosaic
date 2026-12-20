# Fine green fence beside the red train

The completed Stage 1B and Stage 2 EMAs resolve more nominal wire contrast than Quality in both cab crops, yet the left openings often collapse. Stage 2 retains 18% / 22% on the left and 31% / 31% on the right. Across both ROIs one nominal dark speck remains. The station fit gives six in Stage 1B and four in Stage 2. Both profiles, the two camera JPEGs and the independent ISO 100 reference are on the boards. [Stage 1B board](results/native-nafnet-warm-corpus-v2-240000/cab.png) · [Review](results/native-nafnet-warm-corpus-v2-240000/report.md) · [Stage 2 board](results/native-nafnet-corpus-v2-optics-024000/cab.png) · [Review](results/native-nafnet-corpus-v2-optics-024000/report.md)

The [100-update input correction](nafnet-detail.md#first-100-updates) clears the detected specks in all four cab crops. The left crossings still break. Only the cab has been reviewed for this pilot.

At Stage 1B +20k, the two nominal left wire contrasts fall to 19.2% / 24.4% and the right to 31.9% / 35.6%. All eight directional measurements across the two profiles still exceed Quality. The original cab crops show 17 dark specks at nominal ISO 6400 and 23 at the station fit. Each falls on an unusually negative green sensor sample. [Weight trace and input controls](results/nafnet-speck-paths/report.md) · [Both ROIs, profiles and JPEGs](results/native-nafnet-warm-corpus-v2-020000/cab-review/cab.png) · [Interim review and controlled wire endings](results/native-nafnet-warm-corpus-v2-020000/review.md)

At 80k, warm NAFNet retains 21% / 26% of the left nominal wire contrast and 34% / 37% on the right. Both ROIs still lose crossings. Each noise profile yields 25 dark specks across the two crops. The same detector finds zero in Quality and zero after replacing unusually negative samples in diagnostic RAW copies. [Both priors and camera JPEGs](results/native-nafnet-warm-080000/cab.png) · [RAW-copy test and complete review](results/native-nafnet-warm-080000/report.md)

Warm NAFNet at 6k retains 18.1% / 21.4% of the independent ISO 100 left cab contrast and 27.9% / 29.9% on the right under nominal ISO 6400 conditioning. The 14k warm hybrid retains 4.2% / 7.9% and 9.3% / 12.4%. A RAW-copy intervention reduced dark-speck counts from 33 to 6 and 52 to 18 respectively across the two regions. [Native speck comparison](results/native-bakeoff-triage/cab-specks.png) · [Camera JPEGs and independent reference](results/native-bakeoff-triage/fixed/cab.png) · [Methods and both priors](comparisons/unified-frame/native-bakeoff-triage.md#ochanomizu-specks-and-mesh-crossings)

From 500 to 2,000 updates the warm NAF-X nominal left wire contrasts fall from 47.6% / 45.9% to 27.2% / 34.0%. The independent ISO 100 exposure shows the crossings still missing under both noise priors. [Matched cab comparison](results/native-nafx-warm-002000/ochanomizu/cab.png) · [2,000-update native review](comparisons/unified-frame/native-nafx-2000.md)

At 500 updates, warm NAFNet retains 5.3% and 6.6% of the two nominal left cab-wire contrasts. Warm NAF-X retains 47.6% and 45.9%, with substantial chroma noise. The station fit gives NAF-X 54.3% and 53.7%. [Both warm models, both priors and camera JPEGs](results/v11-backbone-gate0/ochanomizu-warm-000500/cab.png) · [Matched review](comparisons/unified-frame/native-optimizer.md#matched-500-update-checkpoints)

The two-block NAF-X shifts the nominal left wire contrasts to 38.4% and 48.9%. The asinh NAFNet retains 4.2% and 5.5%. The registered crops show mottling between the hybrid’s wires and isolated dots in the NAFNet cab. [One and two hybrid blocks](results/v11-backbone-gate0/ochanomizu-hybrid-depth-000500/cab.png) · [Tanh and asinh](results/v11-backbone-gate0/ochanomizu-naf-range-000500/cab.png)

At 150 updates, the revised NAFNet denoises the ISO 6400 cab more strongly and leaves only 11% and 16% of the two left wire contrasts. Changing its tail to asinh retains 15% and 20%. Both shallow NAF-X depths retain about 57% and 60% with conspicuous chroma noise. [Warm starts and camera JPEGs](comparisons/unified-frame/native-optimizer.md#nafnet-and-naf-x-at-150-updates) · [Tanh and asinh](results/v11-backbone-gate0/ochanomizu-naf-range-000150/cab.png) · [One and two blocks](results/v11-backbone-gate0/ochanomizu-hybrid-depth-000150/cab.png)

At 150 updates, the local X-Restormer, NAFNet and NAF-X runs retain over half of the nominal cab-wire signal, while color noise still obscures the crossings. Both noise profiles and both camera JPEGs are shown. [Native cab boards and contrast](comparisons/unified-frame/native-backbones.md#ochanomizu-at-150-updates)

The crossed Bayer and narrow decoders retain 22.4% and 21.3% of the weak nominal left cab diagonal. Exposure conditioning reaches 29.8% and a local two-green measurement reaches 29.5%, versus 29.0% for their circular-pupil parent. The fixed rank-four transfer reaches 23.8% on that same diagonal. All five retain more wire texture than Quality. [Left and right, both camera JPEGs and noise profiles](comparisons/unified-frame/single-decoder-comparison.md) · [Local green conditioning and continued texture at crossings](comparisons/unified-frame/local-green-conditioning.md)

The 32k PSF continuation recovers 33.5% / 22.9% of the nominal left cab modulation and 39.7% / 37.5% on the right. The lower crossing fades below the horizontal bar. A separate experiment that predicted withheld green samples from repeated patches also lost fine contrast. [32k native comparison](comparisons/unified-frame/optical-teacher-controls.md#psf-initialization-32k) · [Green-phase prediction and independent photographs](comparisons/unified-frame/photographic-response.md)

In DSCF3842 the phase relationship of the two wire families is measurable, but adding sum- and difference-frequency observations changes independent green-site prediction error by less than 0.002 dB on either side. The measurement uses fixed frequencies and does not change rendering. [Withheld green sites and independent simulated crossings](comparisons/unified-frame/photographic-response.md#can-the-mixed-frequencies-predict-a-faint-wire)

The photographic and noise-covariance fits recover 27.6% and 27.7% of the nominal left cab’s faint direction. Their right crossings hold more contrast. The 24k camera and optical-teacher trajectories reach 23.8% and 23.3% on the same left diagonal. [Both ISOs, camera JPEGs and measured wire response](comparisons/unified-frame/photographic-transfer.md) · [24k native comparisons](comparisons/unified-frame/optical-teacher-controls.md)

The three-window spectral test raised the nominal weak left response to 31.8%, with a 0.48-point increase in mean leakage on interrupted simulated wires. [Native comparison of both cab crops and priors](comparisons/unified-frame/material-partition.md#three-spectral-windows-on-the-same-raw-exposure)

The matched internal-threshold fits retain 26.5% and 26.6% of the weak nominal left diagonal, compared with 29.0% for their parent. Both right crossings soften at either noise setting. [Both profiles, native images and independent references](comparisons/unified-frame/cfa-and-photographic-readouts.md#can-internal-activation-thresholds-separate-noise-from-detail)

Photographic phase fitting strengthens denoising but loses 4.5 points on the weak nominal left diagonal relative to its parent. Woven 16k and physical-camera 20k reach 22.6% and 23.6% in this direction. [Photographic fit](comparisons/unified-frame/cfa-and-photographic-readouts.md) · [Woven and physical-camera continuations](comparisons/unified-frame/optical-teacher-controls.md)

The circular-aperture decoder preserves both mesh profiles of the layerwise fit. Independent-teacher 12k and differential-photo 16k have weaker left and right crossings. [Calibrated optical fit](comparisons/unified-frame/shared-decoder.md#training-the-decoder-on-circular-pupil-images) · [Two independent-read trajectories](comparisons/unified-frame/optical-teacher-controls.md)

The trained layerwise mixture preserves the matched control’s real mesh. The 2,500-update full continuation loses contrast on both cab directions. [Shared decoder study and fixed native targets](comparisons/unified-frame/shared-decoder.md)

The matched material control reaches 49.7/28.9% on the nominal left and 58.8/49.8% on the right. Separately suppressing exterior texture reduces all eight wire measurements. The control also leaks more into simulated occlusions. [Independent ISO 100 images, both JPEGs and the ablation](comparisons/unified-frame/material-partition.md)

Recording the native green components showed that the RGB residual subtracts contrast from both wire families. [Signed measurements on the registered grid](comparisons/unified-frame/photographic-response.md#signed-contributions-to-the-two-cab-diagonals)

The learned spatial orientation output improves both sides yet leaves the weak nominal left diagonal at 27%, with measurable texture spill at wire boundaries. [Two profiles, both JPEGs and independent leakage tests](comparisons/unified-frame/photographic-response.md#spatial-support-predicted-by-the-rgb-decoder)

At the transported read origin the nominal ISO 6400 cab has 37% / 24% of reference contrast on the left and 44% / 42% on the right. The fitted station profile gives 36% / 33% and 43% / 42%. The weak diagonal fades under the crossbar in the independently inspected 12k decoder-rate, 12k differential-photo and 28k camera-source reconstructions too. [Registered observations and endpoint comparisons](comparisons/unified-frame/optical-teacher-controls.md#native-detail-and-noise)

The 12k joint optical model was reviewed on both standing GFX pairs and each fixed IFC prior. It preserves more of the right cab lattice than Quality, loses the weak left diagonal below the bar and leaves dark patches inside the broader station fence. PyTorch and TensorRT at the same 1024 grid show similar native detail. [Camera teacher endpoints](comparisons/unified-frame/optical-teacher-controls.md) · [Native 102 MP grid comparison](comparisons/unified-frame/optical-response.md#end-to-end-runtime-of-the-joint-12k-checkpoint)

The full-sensor CA study replays the packaged unified and paired-lens 2k models with per-exposure radial calibration. [Captures and conditioning](comparisons/unified-frame/full-sensor-registration.md#captures-negative-controls-and-runtime) The paired 2k signed-interpolation control also covers both fences, both cab profiles, the IFC lamp and open sky. [Native review](comparisons/unified-frame/signed-interpolation.md#highlights-and-fine-structures)

[Current Fast and Quality native crops](comparisons/smooth-sky/cab.png) · [Fixed-set review and settings](comparisons/smooth-sky/README.md#detail-checks) · [0.2.2 replay](comparisons/clipped-lights/README.md#fixed-set-replay)

[Fast and Quality versus RawNIND and darktable AMaZE + wavelets](comparisons/README.md) shows both DSCF3842 cab crops at +4 EV using the nominal ISO 6400 profile. [Matched controls on both fences](comparisons/fence-replay.md#what-changes-the-cab-mesh) show the effects of the noise estimate, tile policy and grain filter.


**Review map updated December 6, 2026.** The released Spectral CA model resolves both directions of the cab mesh. Wire spacing is closer to the independent ISO 100 photograph than with Quality, while the right intersections remain too round. The earlier Corpus 100k study tested a separate `--scene-detail` component, including its cyan speck and weak left crossings. [Native release comparison](results/spectral-ca-measured-v1/cab-native.png) · [Measured crossing shapes](results/spectral-ca-measured-v1/wire-crossings.png) · [Historical Corpus component](scene-detail.md#standing-gfx100s-review)

| Review | Relevant outcome |
| --- | --- |
| [Local modulation from disjoint green photosites](comparisons/unified-frame/photographic-response.md#recovering-local-modulation-from-withheld-green-photosites) | A monochrome fit reaches 56/46% on the nominal left and 55/61% on the right but carries texture onto the post. The edge-aware control loses crossings. [Native pixels](results/unified-photographic-response/bayer-phase/refit-native.png) |
| [Weight average, continuous 16k and optical teacher controls](comparisons/unified-frame/optical-teacher-controls.md#native-detail-and-noise) · [Wire gain and local support](comparisons/unified-frame/photographic-response.md#how-much-of-the-mesh-contrast-has-local-sensor-support) | The weak left direction still disappears under the crossbar. Raising the carrier gain strengthens the mesh but also carries modulation past known occlusions. [Continuous 16k](results/continuous-long-16000/cab.png) · [Both priors and ISO 100 references](results/unified-photographic-response/crossing-support-cab.png) |
| [Camera-source 16k, paired sharp targets 12k and calibrated lens presence 12k](comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) | Both right directions remain visible. The weaker nominal left wire reaches only 25%, 25% and 27% of the independent ISO 100 observation. [Camera-source crops and JPEGs](results/source-radiance-16000/cab.png) · [Paired targets](results/identifiable-psf-12000/cab.png) · [Calibrated presence](results/blind-presence-12000/cab.png) |
| [Optical Joint cab component replay](comparisons/unified-frame/photographic-response.md#fine-photographic-structure) | On the nominal left cab the decoder alone recovers 2.8/3.6% of ISO 100 contrast. The measured component restores both directions. The complete model retains 76.9/65.5%. |
| [Continuous 12k, block-color 10k, independent readouts 4k and blind optics 12k](comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) · [Directional fits](comparisons/unified-frame/photographic-response.md#directional-support-at-real-occlusions) | The weaker left diagonal remains incomplete. The cross-phase fit raises its nominal contrast to 31.1% and also increases measured leakage. [12k with both ISO references](results/continuous-long-12000/cab.png) · [Packed 7.5k cab](results/packed-camera-anchor-7500/cab.png) |
| [Continuous sensor noise, optical teaching and edge-profile training](comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) | The right crossing is discernible with both noise profiles. A pale direction on the left and spurious structure near the post persist. [10k cab and matched camera JPEGs](results/continuous-long-10000/cab.png) · [8.8k profile fit](results/profile-psf-8800/cab.png) |
| [Repeat exposures, translated surfaces and fitted optics](comparisons/unified-frame/photo-variance-phase.md#native-detail-and-false-texture) | All three restore the right crossing more clearly than Quality. The weaker left direction remains pale, and a short dark diagonal appears near the vertical post. Both profiles and both camera JPEGs are in the [variance](results/repeat-variance-4000/cab.png), [translation](results/phase-exposures-6000/cab.png) and [optical](results/psf-channel-8800/cab.png) boards. |
| [Camera-source sampling and photographic materials](comparisons/unified-frame/source-sampling.md) | In the [6k](results/source-radiance-6000/cab-native.png) and [8k](results/source-radiance-8000/cab-native.png) camera-sampling runs, the weak left wire falls from 29% to 27% under nominal conditioning. [Photographic materials](results/photographic-surfaces-6000/cab-native.png) retain 28%. [Noise-normalized risk](results/local-risk-floor-4000/cab-native.png) reaches 33% and shows a short trace near the cab post. |
| [Longer training and optical conditioning](comparisons/unified-frame/camera-trajectory.md) | The weaker nominal left direction falls to 29% for [paired 8k](results/paired-lens-8000/cab-native.png). [Read likelihood](results/read-likelihood-2000/cab-native.png) and the [optical encoder](results/optical-encoder-4000/cab-native.png) remove a deep cab speck but retain only 36% and 32% of that direction. |
| [Occlusion and other training controls](comparisons/unified-frame/training-controls.md) | [Occluded materials](results/occluded-transfer-2000/cab-native.png) give left 51/36% and right 56/50% nominal. The black pit beside the post disappears. [Balanced gradients](results/balanced-tasks-2000/cab-native.png), [green-reference attention](results/green-spectrum-8000/cab-native.png) and [packed proximal](results/packed-prox-7500/cab-native.png) include both noise profiles and camera JPEGs. |
| [Paired optics and color-risk training](comparisons/unified-frame/paired-optics.md) | The [paired 2k model](results/paired-lens-2000/cab-native.png) gives nominal left 48/37% and right 56/49%. [Color 2.5k](results/color-risk-2500/cab-native.png) reaches 50/39% and 59/52%. The [15k packed model](results/packed-sensor-15000/cab-native.png) adds colored grain despite strong right-hand station-fit contrast. |
| [Calibrated camera projection and read-noise likelihood](comparisons/unified-frame/read-likelihood.md) | The [7k projection](results/calibrated-camera-7000/cab.png) nearly erases the nominal left mesh. The [1.5k wide carrier with the revised input](results/read-likelihood-1500/cab-pits.png) removes dark pits and gives left 55/40%, right 60/55%. |
| [Wide spectral input and learned proximal update](comparisons/unified-frame/carrier-and-proximal.md) | The 500-update spectral model reaches 60.0/54.8% of ISO 100 contrast in the right cab and 50.3/40.9% on the left. The [2.5k camera projection](results/camera-stem-2500/cab.png) leaves only 3/5% and 12/11% nominal contrast. The 7.5k proximal model retains granular color noise and dark specks. [Spectral crop](results/linear-spectrum-500/cab.png) · [Proximal crop](results/prox-only-7500/cab.png) |
| [Coupled attention at 2.5k](comparisons/unified-frame/native-attention.md#matched-camera-noise-training) | The left cab loses both wire directions under nominal conditioning. The right shows predominantly one. [Both priors and camera JPEGs](results/native-frame-coupled-host-2500/cab.png) |
| [Packed sensor 7.5k and learned update at 5.5k](comparisons/unified-frame/native-sensor.md#what-the-learned-detector-update-preserves) | The learned update reduces speck depth. Both forks still lose crossings under grain on both cab crops. [Both priors and camera JPEGs](results/packed-parent-7500/cab.png) |
| [Native attention warm start, 2,500 updates](comparisons/unified-frame/native-attention.md) | Left 5.4/3.4% and right 46.3/12.1% under nominal ISO 6400. The post remains clear while most left intersections disappear. |
| [Green-spectrum DRUNet, matched 64k trajectory](comparisons/unified-frame/spectrum.md) | Left 8.0/7.8% and right 46.4/29.9% at nominal ISO 6400. Its learned spectrum contribution on the left is below 0.3 percentage point. [Native comparison and ablation](results/unified-frame-spectrum-v9/controls/spectrum-native.png) |
| [Window-attention DRUNet, 64,000 updates](comparisons/unified-frame/README.md#completed-a100-run) | Left 8.6/7.1% and right 46.1/29.1% at nominal ISO 6400. The separate station fit gives higher contrast. [Native cab and camera references](results/unified-frame-v7/cab.png) |
| [Sensor-frame DRUNet with independent crossing materials](comparisons/unified-frame/factorial.md#registered-native-crops) | The 13,000-update matched branches retain very little of either left-hand diagonal. On the right, the result differs by wire direction and noise conditioning. [Native comparisons with both camera JPEGs](results/unified-frame-factorial-v8/cab.png) |
| [Standalone signed-GAT restoration](comparisons/unified-physics/README.md#registered-comparisons) | Both cab regions, conditioning profiles, directional contrasts, ISO 100 and camera JPEG references. |
| [Single-pass optical models](comparisons/ca-optical-inverse/README.md) | Readout contrast spans 63–88% under the two priors. Joint training reaches 77/66% left and 69/72% right at nominal ISO 6400. Its weakest transferred-profile direction is 57%. Crossings become fainter and small left windows can still lose a diagonal. [Readout, two JPEGs and ISO 100](results/ca-optical-inverse-v1/cab.png) · [Joint decoder with the same references](results/ca-optical-joint-v1/cab.png) |
| [Boundary-aware Spectral CA](comparisons/spectral-boundary/README.md) | The two wire directions reach 87/73% left and 84/87% right at nominal ISO 6400. All eight whole-crop values clear 63% across both priors. Some crossings are too round, and the right mesh carries colored variation. [Both JPEGs and the independent ISO 100 exposure](results/spectral-ca-boundary-v1/cab.png) · [Measured CFA color](results/spectral-ca-boundary-v1/cab-detector-color.json) |
| [Four Spectral CA support models](comparisons/spectral-support/README.md) | Spatial support keeps 59–82% across both directions and priors. Directional support reduces false crossings and reaches 49.8% on the weakest diagonal. The chromatic model gives 47.3–69.3% and visible purple-green variation on the right. [Chromatic and directional models, both JPEGs and ISO 100](results/spectral-ca-chromatic-v5/cab.png) · [Spatial and local models](results/spectral-ca-context-v3/cab.png) |
| [Spectral CA](comparisons/spectral-ca/README.md) | The released model reaches 60–93% of ISO 100 coherent contrast over both sides, directions and priors. All 16 nominal right windows clear 50% in both directions, versus 11/16 in each direction on the left. Several openings remain rounded. [Both JPEGs and the trained parent](results/spectral-ca-measured-v1/cab.png) · [Signed measurements](results/spectral-ca-measured-v1/cab-contrast.json) |
| [Standalone Direct CA](comparisons/direct-ca/README.md#general-denoising-and-standing-scenes) | Most crossings disappear into colored patches under the nominal profile. The transferred profile restores faint traces. Quality retains more of the diagonals on both sides. [Both profiles, ISO 100 reference and both JPEGs](results/direct-ca-v1/cab.png) |
| [Calibrated Quality with joint CA](comparisons/celebration/README.md#standing-scene-review) | Both cab sides and both profiles are shown with Fast, Quality, the ISO 100 render and both JPEGs. Diagonal traces remain stronger on the right. Many crossings visible at ISO 100 still disappear. [Native board](results/ca-corpus-v1/cab.png) |
| [Native 100k, mixed 1472/16 deployment](native-corpus-budget.md#real-camera-review) | Both priors and both sides retain the rail. The nominal neural output smooths away most crossings. The separate wire fit and its gap error are reviewed with the ISO100 AHD and both camera JPEGs. |
| [Completed native Corpus 100k EMA](native-corpus-100k.md#completed-100000-update-retrain) | The rail survives under both priors. Most nominal crossings disappear. The transferred right crop retains short diagonal streaks. Both camera JPEGs and the ISO100 AHD reference are included. |
| [Native Corpus 50k EMA](native-corpus-100k.md#update-50000) | Both priors retain the rail. A few diagonal traces survive on the transferred right crop. Most crossings are missing on both sides. [Residual grain suppression](native-corpus-grain.md#update-50000) reduces broad patches. [Bounded wire fitting](native-corpus-mesh.md#real-captures-and-runtime) recovers both right-hand directions with some continuation over the rail. Both camera JPEGs and the ISO100 AHD reference are included. |
| [Native Corpus 18k EMA](native-corpus-100k.md#update-18000) | The rail is visible under both priors. A few right-hand diagonals emerge under transferred conditioning, with most crossings missing. The matched ISO100 AHD and both JPEGs are included. [Residual grain suppression](native-corpus-grain.md#faint-texture-and-false-crossings) reduces color patches and leaves the smallest crossings unresolved. |
| [Native Corpus 5k EMA](native-corpus-100k.md#update-5000) | Both priors preserve the rail incompletely and miss most fine crossings. Color patches remain. [Tapering the overlap](native-corpus-deployment.md#tile-seams-and-flat-shading) suppresses the straight tile boundaries. |
| [Native Corpus 1k training checkpoint](native-corpus-100k.md#real-captures-at-update-1000) | Both profiles and both sides inspected. Large color patches remain and most fine crossings are absent. The [flat-shading correction](native-corpus-100k.md#correcting-flat-shading-within-the-export-budget) leaves all four cab crops visually identical. |
| [Packed, FP8, multiscale and flow](packed-unfolded-review.md#native-capture-review) | Four endpoints on both sides and both priors. The fine crossings fade and colored specks persist under the transferred prior. Includes the two camera JPEGs |
| [Fast Corpus 100k export](fast-scene-102.md#standing-gfx100s-review) | Both profiles and both sides against ISO100 AHD and camera JPEGs. The diagonals become regular, with violet tint and reduced rail contrast, especially under the nominal prior |
| [Corpus 100k scene detail](scene-detail.md#standing-gfx100s-review) | Both left/right ROIs and both priors, with the ISO100 AHD reference and both camera JPEGs. Native right nominal CLI crop equals the full TIFF |
| [Full-frame tile readback](gb10-tile-readback.md#standing-gfx-comparisons) | V120 and Corpus at 512/native and 1152/adaptive reproduced both cab crops under both noise priors. The left speck and missing right-hand crossings remain visible |
| [Adaptive DINO previews on V120 and Corpus 100k](gb10-adaptive-preview.md#standing-gfx-comparisons) | Left/right cab, 512 and 1152 tiles, both priors and JPEGs. The darker left patch retains mottling and a cyan speck. Several right-hand crossings stay incomplete |
| [Fused Malvar interpolation on V120 and Corpus 100k](gb10-malvar.md#standing-gfx-checks) | Both tile sizes match the left and right display crops under both noise priors. The fine crossings remain incomplete beside the camera JPEGs |
| [Native region export on V120 and Corpus](sensor-roi.md#standing-gfx-checks) | Each left/right crop matches its full-grid display under both established noise priors at 512 and 1152 pixels. The boards include both camera JPEGs |
| [Compact Bayer inputs on V120 and Corpus 100k](gb10-bayer-inputs.md#standing-gfx-comparisons) | Both tile sizes reproduce the earlier left/right crops under both priors. Missing crossings and directional background texture remain visible beside both camera JPEGs |
| [Partial clipping on V120 and Corpus](partial-clipping.md#standing-gfx-comparisons) | Left/right display pixels match the baseline under both cab noise priors. Both camera JPEGs are included and weak crossings remain incomplete |
| [FP16 encoder on V120 and Corpus 100k](gb10-encoder-precision.md#standing-gfx-comparisons) | Left and right under both priors at 512 and 1152 pixels. Nominal crossings remain incomplete and the transferred right cab shows directional texture. Both camera JPEGs included |
| [GB10 RGB16 export on V120 and Corpus 100k](gb10-export.md#standing-gfx-comparisons) | Both full frames under both priors match the earlier writer exactly. New boards show decoded auto-headroom TIFFs at ×16 with both camera JPEGs |
| [512 and 1152-pixel tiles on V120 and Corpus 100k](gb10-tile-geometry.md#standing-gfx-comparisons) | Full-frame tile grids, left and right cab, both priors and both camera JPEGs. At ×16 some right-hand diagonals soften at 1152 and nominal crossings remain incomplete |
| [Neutral highlights on V120 and Corpus 100k](neutral-highlights.md#standing-gfx-comparisons) | All left/right cab crops under both noise profiles match the earlier display pixels. Fine nominal crossings remain incomplete |
| [ADC-only detail on V120 and Corpus 100k](adc-detail.md#standing-gfx-comparisons) | Both positive-noise profiles bypass the correction. All four cab crops per model match their earlier native panels. Nominal crossings remain incomplete |
| [V120 residual block removal](v120-residual-depth.md#102-mp-speed-and-standing-gfx-comparisons) | The encoder omission strengthens some right-hand diagonals under the transferred profile. Fine crossings remain incomplete |
| [V120](v120-tensorrt.md#standing-gfx-scenes) and [Corpus 100k TensorRT FP16](v120-tensorrt.md#corpus-100k) | At ×16 both profiles retain incomplete crossings. Each left/right native crop differs from eager FP16 by at most one sRGB8 code. The [specialized projection](v120-tensorrt.md#faster-fp32-measurement-projection) and the [fused RGB input and output](drunet-output-speed.md#standing-gfx-comparisons) reproduce these compiled crops exactly |
| [Corpus 100k and V120 clipped-tile inference](clipped-context.md#standing-gfx-scenes) | Both models preserve both mesh crops under both priors. One tile elsewhere in DSCF3842 qualifies, on the white and blue sign |
| [V120 linear TIFF headroom](v120-linear-headroom.md#full-frame-and-standing-gfx-checks) | Decoded scale 1, scale 4 and auto exports retain similar dark texture and incomplete fine crossings in both ROIs and profiles at ×16. [Decoded DNGs](dng-headroom.md#full-frame-gfx100s-and-cab-mesh) match all four auto TIFF crops |
| [V120 FP16 and highlight guard](v120-guarded-precision.md#standing-gfx-comparisons) | All cab tiles take the FP16 route under both profiles. The transferred profile shows more diagonal texture. Fine crossings remain incomplete |
| [Along-wire pooling on Local 50k](detail-phase-pooling.md#standing-gfx100s-comparisons) | The second nominal right direction has 20 local allocations and zero along-wire extensions. The two profiles retain weak and interrupted crossings |
| [Measured weak-wire amplitude](detail-phase-amplitude.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. No extra amplitude is supported for the second nominal right diagonal among its 20 eligible stations. The rendered fine crossings remain incomplete |
| [Multiple wide Bayer nominations](detail-phase-shortlist.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The second measured right direction passes at 20 of 25 nominal stations versus 4 with one nomination. Right diagonal texture changes subtly and fine crossings remain incomplete |
| [Validated wide Bayer nominations](detail-crossfit-phase.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. Calibrated changes to transferred left/right are 0.496/1.497 DN16 RGB RMS. Earlier measured right frequencies pass at 22/20 of 25 stations when supplied, versus 8/4 in the ordinary search. Fine crossings remain incomplete |
| [Wider Bayer frequency nomination](detail-wide-phase.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The harmonic-aware lock changes the transferred left/right by 0.213/0.435 DN16 RGB RMS. Changes to existing diagonals are subtle and visible crossings remain incomplete |
| [Reserved Bayer phase for weak-wire routing](detail-phase-routing.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The full local check changes transferred left/right by 0.769/2.184 DN16 RGB RMS. Visible fine crossings remain incomplete |
| [Shared-target and continuing-wire gains](detail-shared-oracle.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. Shared lock changes the transferred left/right crops by 0.739/0.888 DN16 RGB RMS. Full strength changes their existing diagonals and mottling, with crossings still incomplete |
| [Weak-wire gain training](detail-wire-gate.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The calibration locks reproduce Local 50k. At full diagnostic strength the higher-weight head changes the transferred crops by 6.571/6.021 DN16 with no clear continuity gain |
| [Weak-wire proposal headroom](detail-directional-proposal.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The parent-phase proposal changes left/right by 0.119/0.137 DN16 nominal and 0.153/0.181 transferred above the earlier Bayer blend. Fine crossings remain incomplete |
| [Bayer routing across contrast levels](detail-regime-router.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The branchwise mixture changes left/right by 0.210/1.069 DN16 nominal and 0.579/0.542 transferred. Fine crossings remain incomplete |
| [Weak-detail training across redraws](detail-redraw-gate.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. Redraw stability changes the left/right crops by 0.379/1.818 DN16 nominal and 2.981/1.528 transferred. Some diagonals remain visible and fine crossings remain incomplete |
| [Direct weak-detail response](direct-detail-response.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The locked response head changes the left/right crops by 0.031/0.188 DN16 nominal and 2.446/4.223 transferred. Some transferred segments gain contrast and fine crossings remain incomplete |
| [Trained exterior scene gate](scene-detail-selector.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The aligned head changes the right crop by 0.273 DN16 nominal and 0.810 transferred, with fine crossings incomplete |
| [Color evidence for connected gaps](cfa-gap-support.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The affine green and color outputs are equal on the right and fine crossings remain incomplete |
| [Connected gap support](junction-occlusion.md#standing-gfx100s-comparisons) | Both ROIs, both profiles and both camera JPEGs viewed at ×4 and ×16. The connected affine correction uses the same support as whole-region affine on the right. Fine crossings remain incomplete above Local 50k and Corpus 100k |
| [Independent phase selection](adaptive-junction-phase.md#standing-gfx100s-comparisons) | Both ROIs, noise profiles and JPEGs viewed at ×4 and ×16. The 0.5-SD margin nominates affine on the right. Its local support variant changes the right ROI by 0.274 and 0.321 DN16 RGB RMS, with fine crossings still incomplete |
| [Spatial junction phase](spatial-junction-phase.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The fitted curve returns the regional RAW refit. The affine phase changes the right ROI by 0.13 and 0.17 DN16 RGB RMS, with fine crossings still incomplete |
| [Regional junction refit](junction-regional-refit.md#standing-gfx100s-comparisons) | Both ROIs, profiles and both JPEGs viewed at ×4 and ×16. The right crop changes by 1.90 and 1.99 DN16 RGB RMS. Fine intersections remain incomplete |
| [Context-conditioned detail retention](context-conditioned-detail.md#standing-gfx100s-comparisons) | Both ROIs, profiles and both JPEGs viewed at ×4 and ×16. Lower variance reveals more right diagonals with strong mottle and color speckles. The bounded gate leaves the fine crossings incomplete |
| [Red and blue evidence for junctions](cfa-junction-phase.md#standing-gfx100s-comparisons) | Both ROIs and noise profiles viewed at ×4 and ×16 alongside AHD and both JPEGs. The fixed dose changes the right crop by 0.51 and 0.52 DN16 RGB RMS. Fine crossings remain uneven |
| [Local wire check for a junction sideband](local-junction-support.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. Right changes by 2.67 and 2.77 DN16 RGB RMS versus masked internal phase, with uneven crossings and retained mottle |
| [Masked internal phase](local-internal-phase.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The left diagonals change subtly by 2.16 and 2.30 DN16 RGB RMS versus station-capped phase. Both fine crossings remain incomplete |
| [Station-capped phase](local-replicated-phase.md#standing-gfx100s-comparisons) | Both ROIs and profiles reviewed at ×4 and ×16 with AHD and camera JPEGs. Left changes by 0.072 DN16 RGB RMS nominal and 0.041 transferred versus nearby phase. Right reproduces nearby phase and fine crossings remain incomplete |
| [Independent phase with ambiguous rank](local-unranked-phase.md#standing-gfx100s-comparisons) | Both ROIs and profiles reviewed at ×4 and ×16. Left changes by 1.42 DN16 RGB RMS nominal and 1.37 transferred versus nearby phase, with incomplete crossings. Right reproduces nearby phase |
| [Nearby RAW phase fallback](local-near-phase.md#standing-gfx100s-comparisons) | Both ROIs and profiles viewed at ×4 and ×16 with AHD and both JPEGs. The right crop changes by 2.44 DN16 RGB RMS nominal and 1.60 transferred versus weak phase contrast. Weak diagonal contrast shifts locally, with incomplete crossings and mottle |
| [Weak phase contrast](local-weak-contrast.md#standing-gfx100s-comparisons) | Both ROIs and noise profiles reviewed at ×4 and ×16 with AHD and both JPEGs. Both right crops reproduce the fixed guard because the donor phase is inconsistent. Fine crossings remain incomplete |
| [Curved phase transport](local-curved-phase-transport.md#standing-gfx100s-comparisons) | Both ROIs and noise profiles viewed at ×4 and ×16 with the ISO100 AHD and both JPEGs. Only the left donor of each right crop repeats the weak phase. Extrapolating it to the right crop still gives incompatible predictions and fine crossings remain incomplete |
| [Exterior phase guard](local-phase-extent.md#standing-gfx100s-comparisons) | Both ROIs and profiles viewed at ×4 and ×16 with AHD and both JPEGs. The right crops use the uniform fallback because phase is inconsistent across donors. Fine crossings and mottle remain |
| [Local support for the weak correction](local-weak-support.md#standing-gfx100s-comparisons) | Both ROIs and profiles viewed at ×4 and ×16 with AHD and both JPEGs. The left stays at the combined fit. On the right the tests change diagonal contrast subtly, with the same incomplete crossings and background mottle |
| [Separate fit for the weaker direction](local-conditional-posterior.md#standing-gfx100s-comparisons) | Both ROIs, priors and JPEGs viewed at ×4 and ×16. Left uses the combined fit. The weaker right diagonal becomes clearer in places, with incomplete crossings and background mottle |
| [Ring phase prior](local-bayer-presence.md#standing-gfx100s-comparisons) | Both ROIs, priors and camera JPEGs viewed at ×4 and ×16. A diagonal becomes more pronounced on nominal right. The second family and left crossings remain incomplete |
| [Noise-weighted Bayer validation](cfa-predictive-covariance.md#standing-gfx100s-comparisons) | Both ROIs and priors viewed at ×4 and ×16 with AHD and JPEGs. The weighted and covariance checks reproduce the local conditional result. Fine crossings and background mottle remain |
| [Whole-frame graph routes](scene-geodesic-donors.md#native-gfx100s-review) | Both ROIs, priors and JPEGs viewed at native ×16. Nominal right changes 0.89 DN16 RGB RMS versus V120. Other crops reproduce V120 and fine crossings remain incomplete |
| [Spatial color phase from Bayer samples](cfa-relative-phase.md#standing-gfx100s-comparisons) | Both ROIs and noise profiles viewed at native ×4 and ×16. The field and wider held comparison reproduce the local conditional cab output. Fine crossings remain incomplete |
| [Directional signed Bayer color](cfa-directional-chroma.md#standing-gfx100s-comparisons) | Both ROIs and priors viewed at ×4 and ×16 with AHD and JPEGs. Wider color pooling and independent phase reproduce the local conditional pixels. Fine crossings near the post remain incomplete |
| [Held red/blue channel checks](cfa-signed-color-delivery.md#standing-gfx100s-comparisons) | Both ROIs and priors reviewed at ×4 and ×16 with AHD/JPEG references. The conditional fit changes one red window on the transferred left crop. The unconditional fit gives weak strands a greener tint. Fine crossings remain incomplete |
| [Regional Bayer color phase](cfa-regional-phase.md#standing-gfx100s-comparisons) | Both ROIs and priors viewed at ×4 and ×16 with the ISO100 AHD and JPEG references. Regional weighting changes each ROI by at most 0.334 DN16 RGB RMS versus the crop-wide color fit. Fine crossings remain incomplete |
| [Bayer phase across colors](cfa-phase-sharing.md#standing-gfx100s-comparisons) | Both ROIs and noise profiles viewed at ×4 and ×16. Opening the direction rank adds subtle diagonal structure on the left. Sharing red and blue phase changes each ROI by less than 1 DN16 RGB RMS versus green weak-only. Fine crossings remain incomplete |
| [Pooling Bayer phase for the weaker direction](local-pooled-carrier.md#standing-gfx100s-comparisons) | Both ROIs, profiles and references viewed at ×4 and ×16. The weaker-only fit falls back to the fixed correction on the left and changes seven right windows under each prior. Fine crossings remain incomplete |
| [Spatially varying carrier phase](local-carrier-envelope.md#standing-gfx100s-comparisons) | Both ROIs and priors viewed at ×4 and ×16 with AHD and camera JPEGs. The adaptive fit changes four nominal left and three nominal right direction windows. Fine crossings remain incomplete |
| [Learned gains on Bayer-supported carriers](local-bayer-gain.md#standing-gfx100s-comparisons) | Both 192-update EMAs viewed on both ROIs, both priors, AHD and both camera JPEGs. Higher nominal gain makes the right grid more regular. Left crossings remain incomplete near the post |
| [Combined broad and central support](local-nested-support.md#standing-gfx100s-comparisons) | Both ROIs and priors viewed with AHD and both JPEGs at ×4 and ×16. Donors just outside the verification halo preserve more nominal right-cab diagonal continuity with the combined check than with Center 3. Fine crossings remain incomplete |
| [Broad fit with a central support check](local-center-guard.md#standing-gfx100s-comparisons) | Both ROIs and profiles viewed with both JPEGs and ISO100 AHD. Broad verification strengthens the right diagonal grid. Central verification makes smaller changes and fine crossings remain incomplete |
| [Exterior phase transfer and ring-guided correction](local-exterior-phase-transfer.md#standing-gfx100s-comparisons) | Both ROIs, profiles and references viewed at ×4 and ×16. The nearby exterior guide differs from the first local phase by 87.8° on the left at 64 pixels. The ring correction adds less diagonal contrast than the wider local fit, with only small changes to the fine cab mesh |
| [Mixed-optics endpoint](local-optical-mixture-1024.md#standing-gfx100s-comparisons) | Both ROIs, profiles, AHD and both JPEGs viewed at ×4 and ×16. Mixed changes the four crops by 3.09–4.52 DN16 RGB RMS versus sharp regional. The transferred profile shows stronger fragmented diagonals, with broad green-gray patches and incomplete fine crossings |
| [Completed regional weak-wire training](local-regional-wire-1024.md#standing-gfx100s-comparisons) | Both ROIs, profiles, AHD and JPEGs viewed at ×4 and ×16. In the transferred right crop, the regional arm strengthens the first measured direction and retains less of the second than Local 50k. Both arms still show incomplete crossings and broad mottle |
| [Regional weak-wire training at 512 updates](local-regional-wire-512.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The transferred right shows a stronger first diagonal and a soft second family. Broad patches and missing fine crossings remain |
| [Regional weak-wire training at 128 updates](local-regional-wire-128.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs viewed at ×4 and ×16. The regional arm changes the crops by 0.74–1.50 DN16 RGB RMS versus Local 50k. The transferred right has the clearest diagonals and fine crossings stay incomplete |
| [Exterior wire verification](wire-exterior-verification.md#standing-gfx100s-comparisons) | Both ROIs, noise profiles and JPEGs viewed at both displays. The right aperture shows a clearer but overly regular local grid. The two left banks are empty and crossings remain incomplete outside the tested aperture |
| [Held-out frequency refinement](wire-frequency-refinement.md#standing-gfx100s-comparisons) | Both ROIs and profiles reviewed at ×4 and ×16 with both JPEGs. The local right grid stays regular. Supplying the older left donor pair adds one local diagonal per profile with affine refinement and changes neither profile with innovation. Connected left crossings remain missing |
| [Directional support windows](wire-segment-support.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs reviewed at ×4 and ×16. The left donor path changes the two crops by 0.68 and 0.72 DN16 RGB RMS. The right patch stays regular and fine crossings remain incomplete |
| [Regional wire contrast](wire-regional-amplitude.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs reviewed at ×4 and ×16. A wider cap changes the nominal right patch by 5.31 DN16 RGB RMS and makes its regular grid more visible. Both left crops still lack connected crossings |
| [Whole-photo patch covariance](scene-patch-covariance.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs reviewed at ×4 and ×16. Confirmed corrections change the four crops by 0.129–0.230 DN16 RGB RMS. The transferred right remains clearest, with incomplete junctions |
| [Covariance checked on separate donors](scene-patch-crossfit.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs reviewed at ×4 and ×16. Donor validation changes the four crops by 0.024–0.067 DN16 RGB RMS. Both left crops retain missing fine crossings |
| [Wider Bayer windows](scene-patch-width.md#standing-gfx100s-comparisons) | Both ROIs, profiles and JPEGs reviewed at ×4 and ×16. The wider same-band fit changes the four views by 0.039–0.116 DN16 RGB RMS. The transferred right remains clearest, with incomplete fine crossings |
| [Dense nearby Bayer donors](scene-dense-atlas.md#standing-gfx100s-comparisons) | The nominal left changes by 0.287 DN16 RGB RMS and gains signed response at both observed peaks. Both ROIs, priors and JPEGs were viewed at ×4 and ×16. The transferred right remains clearest, with incomplete crossings |
| [Phase-paired donor power](scene-phase-power.md#standing-gfx100s-comparisons) | Both left peak projections rise at equal added correction energy. Both ROIs, priors and JPEG references were viewed at ×4 and ×16. The right second direction remains weak and fine crossings stay incomplete |
| [Query phase consensus](scene-query-consensus.md#standing-gfx100s-comparisons) | Cross-power raises the nominal left change to 0.506 DN16 RGB RMS. Its two peak projections are slightly lower at equal correction energy. Both ROIs and priors were viewed at ×4 and ×16 with both JPEGs. Fine crossings remain incomplete |
| [Shifted Fourier grids](scene-staggered-phase.md#standing-gfx100s-comparisons) | Four-grid averaging raises both right-cab RAW peak projections at equal correction energy. Both ROIs and priors were viewed at ×4 and ×16 with both JPEGs and AHD. Fine crossings remain incomplete |
| [Joint Fourier support](scene-coherent-fourier.md#standing-gfx100s-comparisons) | Joint gating strengthens the transferred right projections at its calibrated gain, with weaker projections at equal correction RMS. Both ROIs, both priors, both JPEGs and AHD were viewed at ×4 and ×16. Fine crossings remain incomplete |
| [Neighboring RAW phase](scene-phase-neighbors.md#standing-gfx100s-comparisons) | Across-wire phase slightly increases the first transferred right projection and weakens the second at equal correction RMS. Both ROIs, both priors, JPEGs and AHD were viewed at ×4 and ×16. Fine crossings remain incomplete |
| [Pooled center and neighboring phase](scene-pooled-phase.md#standing-gfx100s-comparisons) | At equal correction RMS the threshold supplement makes small changes to both transferred right projections. Both ROIs, priors, JPEGs and AHD were viewed at ×4 and ×16. Fine crossings remain incomplete |
| [Separate phase and support](local-wire-gate-support.md#standing-gfx100s-comparisons) | Both ROIs, both noise profiles and both JPEGs were reviewed at the configured and brighter displays. Support-only luma lift is 0.44–1.29 DN16 RMS. The visible fine crossings remain incomplete |
| [Factored luminance correction](local-factored-wire.md#standing-gfx100s-comparisons) | Both ROIs, both noise profiles and both JPEGs were viewed at the configured and brighter displays. The minimum-gain head changes luminance by 0.73–1.12 DN16 RMS, with the same visible crossing gaps |
| [Continuing-wire supervision](local-continuing-wire.md#standing-gfx100s-comparisons) | Both ROIs, noise profiles and JPEGs were viewed. Existing diagonals gain contrast under the transferred profile. Fine crossings remain incomplete, with a mostly unresolved nominal left view |
| [Signed wire supervision](local-wire-response.md#standing-gfx100s-comparisons) | Both ROIs, noise profiles and JPEGs were viewed. Right diagonals remain clearest with transferred conditioning. The full-band arm softens some traces. The aligned arm leaves the fine crossings incomplete |
| [Repeat and gap losses](local-redraw-stability.md#standing-gfx100s-comparisons) | Both ROIs, noise profiles, camera JPEGs and AHD were reviewed. The transferred right diagonals stay clearest. The nominal left crop is mostly smooth, and fine crossings remain incomplete across all arms |
| [Mean and individual redraw losses](local-redraw-average.md#standing-gfx100s-comparisons) | Both noise profiles, both ROIs and both camera JPEGs were reviewed. The transferred profile shows clearer right diagonals, with many fine crossings still missing |
| [Aligned-context difference](aligned-context-delta.md#standing-gfx100s-comparisons) | Both profiles and both JPEG references were reviewed. The relaxed composition changes the four crops by 0.60–1.61 DN16 RGB RMS from Local 50k. Fine cab intersections remain incomplete |
| [Matched local and spatial 50k EMA](scene-50000-native.md#standing-gfx100s-comparisons) | Spatial changes the four crops by 2.17–4.04 DN16 RGB RMS from local-only. Transferred right diagonals remain clearest and fine intersections stay incomplete |
| [Paired fine-detail continuation](local-paired-continuation.md#standing-gfx100s-comparisons) | The transferred profile keeps the clearest right diagonals. The paired arm slightly softens the lattice and leaves fine crossings incomplete. Both ROI pairs, JPEGs and AHD were viewed |
| [Local-only 50k EMA](local-50000-scoped.md#standing-gfx100s-comparisons) | All four crops change by 0.054–0.066 DN16 RGB RMS versus 47.5k. Both ROIs, priors, JPEGs and AHD reviewed. Fine crossings stay incomplete |
| [Registered Corpus/local band blend](local-band-mixture.md#standing-gfx100s-comparisons) | The four crops change by 2.301–2.726 DN16 RGB RMS versus local 47.5k. Both ROIs, priors, JPEGs and AHD reviewed. Transferred right diagonals remain clearest with incomplete crossings |
| [Local and spatial 47.5k with frozen blends](green-covariance-refit.md#standing-gfx100s-comparisons) | Both ROIs, both priors, both JPEGs and AHD reviewed. The newer blend changes the four crops by 0.243–0.991 DN16 RGB RMS. Transferred right diagonals are clearest and fine crossings remain incomplete |
| [Bayer-gated regional damping](scene-mixture-wire-gaps.md#standing-gfx100s-comparisons) | All four crops change by at most 0.811 DN16 RGB RMS versus the band-limited mixture. The transferred right diagonals stay clearest with incomplete crossings. Both JPEGs and AHD were viewed |
| [Corpus 100k with compiled DINO](corpus100k-trt-dino.md#standing-gfx100s-comparisons) | Both ROIs, both priors, both JPEGs and the AHD reference were viewed. The four crops differ from IEEE FP32 by 0.091–0.109 DN16 RGB RMS. Fine crossings remain incomplete |
| [Corpus 100k FP16 batch replay](corpus100k-fp16-batch.md#standing-gfx100s-comparisons) | Both ROIs, priors and JPEG references were viewed at ×4 and ×16. Compiled batch two changes 0.077–0.100 DN16 RGB RMS versus batch four. The transferred right stays clearest, with incomplete crossings |
| [Corpus 100k full-grid overlap sweep](corpus100k-overlap.md#standing-gfx100s-comparisons) | Both ROIs and priors use the original full-frame tile batches. Overlap 32 changes the crops by 2.52–4.85 DN16 RGB RMS versus compiled 64. The transferred right diagonals stay clearest, with incomplete crossings |
| [Corpus 100k TensorRT kernel selection](corpus100k-trt-tactics.md#standing-gfx100s-comparisons) | The four native crops change by 0.078–0.109 DN16 RGB RMS versus eager FP16. Both ROIs, both priors, JPEGs and AHD were viewed, with incomplete crossings |
| [Corpus 100k FP16 cuDNN tuning](corpus100k-cudnn-fp16.md#standing-gfx100s-comparisons) | All four native crops differ by 0.031–0.037 DN16 RGB RMS. Fine intersections stay incomplete. Both priors, ROIs, JPEGs and AHD were viewed |
| [Corpus 100k FP16 tile transport](corpus100k-device-tiles.md#standing-gfx100s-comparisons) | All FP16 transport variants reproduce the same native pixel values in both ROIs and profiles. The transferred right diagonals are clearest and fine intersections are incomplete. Both JPEGs and ISO100 AHD were viewed |
| [Band-limited regional refit](scene-mixture-upper-band.md#standing-gfx100s-comparisons) | Both priors and ROIs change by 3.26–4.37 DN16 RGB RMS versus Corpus 100k. Right diagonals remain clearest under the transferred prior. Both JPEGs and AHD were viewed and fine crossings remain incomplete |
| [Regional endpoint mixture](scene-gated-mixture.md#standing-gfx100s-comparisons) | The blend changes the four crops by 1.98–2.46 DN16 RMS. Both ROIs, profiles, JPEGs and AHD were viewed. The fine crossings remain incomplete |
| [Full-sampling opposite-view checks](full-sampling-detail-check.md#standing-gfx100s-comparisons) | The averaged guide softens right diagonals. The confined-band mix changes 2.51–4.11 DN16 RGB RMS and leaves crossings incomplete. Both ROIs, priors, JPEGs and AHD were viewed |
| [Complementary Bayer checks](split-bayer-neural.md#standing-gfx100s-comparisons) | Full-input changes are 0.11–0.39 DN16 RGB RMS. Both priors, ROIs, JPEGs and AHD were viewed. Fine crossings remain incomplete |
| [Exterior texture covariance](scene-raw-covariance.md#standing-gfx100s-comparisons) | The whole-pattern lift changes both ROIs under both priors by 0.55–1.65 DN16 camera-RGB RMS. Fine intersections stay incomplete. Both JPEGs and the AHD reference were viewed |
| [Single-direction Bayer fallback](bayer-single-direction.md#standing-gfx100s-comparisons) | All checked profiles match the preceding output. A separate transferred-right one-band diagnostic leaves the fine crossings incomplete. Both native ROIs and references were viewed |
| [Missing-signal Bayer phase](bayer-phase-residual.md#standing-gfx100s-comparisons) | The transferred right crop changes by 0.016 DN16 RMS against the previous rotation. Both ROIs, priors, JPEGs and AHD were viewed. Fine crossings remain incomplete |
| [Local Bayer phase rotation](bayer-local-phase-transfer.md#standing-gfx100s-comparisons) | Only the transferred right crop changes, by 0.075 DN16 RMS. Crossings remain incomplete. Both ROIs, both priors, both JPEGs and AHD were viewed |
| [Local Bayer deficit checks](bayer-local-deficit.md#standing-gfx100s-comparisons) | The phase veto changes both ROIs and priors by 0.064–0.183 DN16 RGB RMS. Right diagonals stay visible, with incomplete intersections. Both JPEGs and AHD were viewed |
| [Closer disjoint Bayer donors](bayer-near-donors.md#standing-gfx100s-comparisons) | Nearby RAW strengthens support for the inherited frequencies. Adjustments fail the crop check. Both ROIs and priors keep incomplete intersections, viewed with ISO100 AHD and both JPEGs |
| [Cross-green carrier agreement](bayer-cross-evidence.md#standing-gfx100s-comparisons) | Both ROIs and priors abstain before the new crop check. Viewed the bound prior output with both JPEGs and ISO100 AHD. Fine intersections remain incomplete |
| [Corpus 100k FP16 tile settings](corpus100k-fp16-throughput.md#standing-gfx100s-comparisons) | Both ROIs and profiles viewed with both JPEGs and ISO100 AHD. Larger tiles change background modulation slightly. Fine crossings stay incomplete |
| [Corpus 100k TensorRT inference](corpus100k-faster-inference.md#standing-gfx100s-comparisons) | TensorRT FP16 and selective FP8 keep the same visible diagonals and incomplete fine crossings as eager FP16 across both ROIs and noise profiles |
| [Disjoint exterior Bayer phase](bayer-phase-quadrature.md#standing-gfx100s-comparisons) | Both cab ROIs and profiles show mottling and incomplete fine crossings. The transferred right diagonals remain visible. Both JPEGs and the ISO100 AHD were inspected at native scale |
| [Distant Bayer phase gating](bayer-distant-phase-gate.md#standing-gfx100s-comparisons) | The distant and near Bayer gates retain transferred right diagonals. Fine crossings remain incomplete on both sides with some mottling under both profiles |
| [64-pixel Bayer carrier fitting](bayer-carrier-scale.md#standing-gfx100s-comparisons) | Both directions become clearer, with more visible crossings in the nominal right ROI. The nominal left also improves away from the post. Both profiles retain mottling and overly regular spots |
| [Shared Bayer phase geometry](bayer-shared-phase.md#standing-gfx100s-comparisons) | Checked curvature is rejected in both ROIs and priors. The transferred right crop accepts one frequency shift, with little visible change. Both ISO100 AHD and camera JPEGs remain in the viewed comparisons |
| [Exterior Bayer bend estimation](bayer-exterior-bend.md#standing-gfx100s-comparisons) | Both ROIs and both priors reproduce the fixed 64-pixel fit at display precision. The fine crossings stay incomplete. All four boards were viewed with both camera JPEGs and independent ISO100 AHD |
| [Bend-aligned donor spectra](bayer-warped-spacing.md#standing-gfx100s-comparisons) | Both cab ROIs and both priors reproduce the preceding joint-checked output. Fine crossings stay incomplete. Both camera JPEGs and AHD were viewed |
| [Local amplitude envelopes](bayer-amplitude-envelope.md#standing-gfx100s-comparisons) | Checked variants retain the 64-pixel fit's two visible directions and remaining incomplete intersections. Unchecked attenuation reduces contrast. Both camera JPEGs and the ISO100 AHD were viewed |
| [Adaptive Bayer blending](bayer-phase-shrinkage.md#standing-gfx100s-comparisons) | Adaptive and constant blends retain faint diagonal fragments in both ROIs and profiles. Mottling and incomplete fine crossings persist |
| [Wider Bayer neighborhoods](wide-bayer-neighborhood.md#standing-gfx100s-comparisons) | The eight-donor head slightly strengthens existing right diagonals, especially under transferred conditioning. Fine crossings and mottled patches remain |
| [Competing-wave validation](competing-wave-validation.md#standing-gfx100s-comparisons) | Both profiles and ROIs were viewed with both JPEGs and ISO100 AHD. Nominal right diagonals soften slightly versus directional training, with incomplete crossings |
| [Directional gap supervision](directional-gap-training.md#standing-gfx100s-comparisons) | Both profiles and ROIs were viewed with independent AHD and both JPEGs. The nominal right diagonals strengthen, with incomplete fine intersections |
| [Matched local and spatial 25k models](scene-full-epoch-25k.md#standing-gfx100s-comparisons) | Matched 20k and 25k native views show little change. Transferred conditioning retains more right diagonals than nominal, with incomplete crossings |
| [Matched local and spatial 30k models](scene-full-epoch-30k.md#standing-gfx100s-comparisons) | Both profiles and ROIs were viewed with both JPEGs and ISO100 AHD. Transferred right diagonals remain visible and fine crossings stay incomplete |
| [Matched local and spatial 40k models](scene-full-epoch-40k.md#standing-gfx100s-comparisons) | Both ROIs, both priors and all references were viewed. The transferred right crop retains the clearest diagonals. Fine crossings remain incomplete |
| [Matched local and spatial 35k models](scene-full-epoch-35k.md#standing-gfx100s-comparisons) | Both profiles and ROIs were viewed with both camera JPEGs and ISO100 AHD. The right transferred prior still gives stronger diagonals. Fine crossings and some mottle remain |
| [Within-window phase localization](local-phase-envelope.md#standing-gfx100s-comparisons) | Both profiles and ROIs were inspected with both JPEGs and ISO100 AHD. Existing right diagonals remain, with little visible change and incomplete fine junctions |
| [Learned phase gate mixtures](phase-correction-mixture.md#standing-gfx100s-comparisons) | Both ROIs and profiles were inspected with both JPEGs and ISO100 AHD. The mixes retain some nominal right diagonals that local power suppresses, with less definition than fixed edge contrast. Fine junctions remain incomplete |
| [Reserved Bayer waveform checks with a local edge](phase-edge-validation.md#standing-gfx100s-comparisons) | Both ROIs and profiles were inspected with both camera JPEGs and ISO100 AHD. The photo setting preserves nominal right-side diagonals that the local power gate suppresses. Left-side texture is mottled in places and fine junctions stay incomplete |
| [Local RAW activity gates](phase-activity.md#standing-gfx100s-comparisons) | Both profiles and ROIs were inspected with both JPEGs and ISO100 AHD. Strict gating removes most of the nominal correction. Under the transferred profile, moderate local gates retain some right diagonals with incomplete crossings |
| [Bayer phase on local 20k](quiet-parent-phase.md#standing-gfx100s-comparisons) | Both ROIs and profiles were inspected with both camera JPEGs and ISO100 AHD. The gate strengthens some existing right diagonals. The left lattice is diffuse and fine junctions stay incomplete |
| [Matched local and spatial 20k models](scene-full-epoch-20k.md#standing-gfx100s-comparisons) | Both 20k arms, both profiles and both ROIs were viewed with both JPEGs and ISO100 AHD. Some nominal right diagonals look softer than Corpus 100k. Transferred conditioning shows more fragments with incomplete fine crossings |
| [Indexed Bayer phase and neighbor pairs](compact-spectral-witness.md#standing-gfx100s-comparisons) | Both ROIs and conditioning profiles were reviewed beside both JPEGs and independent AHD. The indexed path reproduces the previous transport output. The added checks leave fine crossings incomplete |
| [Refined weak-wire phase](subbin-spectral-witness.md#standing-gfx100s-comparisons) | Both profiles and ROIs were viewed with both camera JPEGs and independent AHD. The left diagonals stay diffuse and fine right crossings remain incomplete |
| [Exact gap supervision and Bayer witnesses](learned-spectral-gaps.md#standing-gfx100s-comparisons) | Both ROIs and conditioning profiles were reviewed for all new heads alongside both JPEGs and independent AHD. The left lattice stays diffuse and right crossings remain incomplete |
| [Learned spectral corrections](learned-spectral-detail.md#standing-gfx100s-comparisons) | All four cab views were inspected with both JPEGs and ISO100 AHD. Under both profiles the left lattice stays diffuse and right crossings stay patchy |
| [Surrounding RAW spectral priors](scene-spectrum-detail.md#standing-gfx100s-comparisons) | All four cab crops were viewed. The parent-phase lift changes them by less than 0.19 DN16 RGB RMS and leaves crossings incomplete |
| [Local and spatial scene context at 15k](scene-full-epoch.md#standing-gfx100s-at-update-15000) | Both ROIs and profiles were viewed with both JPEGs and ISO100 AHD. The transferred prior shows more right diagonals. Fine crossings stay incomplete |
| [Corpus 100k FP32 and FP16](corpus100k-mixed-precision.md#standing-gfx100s-comparisons) | Both precisions were viewed on each ROI and noise profile alongside both camera JPEGs and ISO100 AHD. The faint diagonal modulation and incomplete crossings look alike |
| [Exterior-frequency wire colour](query-exterior-colour.md#standing-gfx100s-comparisons) | Both profiles and ROIs reproduce the preceding colour check. The fine crossings remain incomplete |
| [Reserved Bayer wire colour](query-signed-colour.md#standing-gfx100s-comparisons) | Confirmed colour preserves both prior profiles and both native ROIs. An unchecked correction changes the left views slightly. The weaker crossings stay incomplete |
| [Dense regional scene context](scene-regional-context.md#standing-gfx100s-comparisons) | Both ROIs and profiles viewed with JPEGs and AHD. The hybrid and 3,072-pixel full preview retain faint diagonals and incomplete crossings |
| [Neighboring Bayer gap localization](query-gap-shoulders.md#standing-gfx100s-comparisons) | Both profiles and ROIs reproduce the shared check with the same faint crossings and mottling. Both JPEG references viewed |
| [Shared Bayer gap check](query-shared-gap.md#standing-gfx100s-comparisons) | Both left proposals fail the local gap check. All four cab outputs and their incomplete fine crossings reproduce the preceding result. Both ROIs, profiles and camera JPEGs viewed |
| [Per-direction wire shape](query-shape-routing.md#standing-gfx100s-comparisons) | Neither left profile confirms a second harmonic. Both routing policies use the softer restricted result. Right crops retain their earlier crossings. Both native ROIs and JPEG references viewed |
| [Checked donor wire shape](query-donor-bandlimit.md#standing-gfx100s-comparisons) | Post-filtering the donor lift softens the left lattice under both profiles and at equal RGB correction RMS. Right outputs reproduce the previous result. Both JPEG references viewed |
| [Exterior donor fallback with checked bands](query-donor-composition.md#standing-gfx100s-comparisons) | Both left profiles show a faint lattice and the right retains the checked-band reconstruction. One additional left band passes the reserved RAW test and contributes little beyond the exterior fit. Both JPEG references viewed |
| [Checked Bayer harmonics](query-checked-junctions.md#standing-gfx100s-comparisons) | Both right profiles support a second harmonic and a difference band. Some crossings look slightly clearer. Mottling and incomplete crossings remain. Both left crops match the previous output |
| [Three-quarter weak amplitude](query-local-gap.md#standing-gfx100s-comparisons) | Both ROIs and both profiles reproduce the exterior-checked output. The right lattice has faint, incomplete crossings |
| [Exterior bent-phase witness](query-exterior-witness.md#standing-gfx100s-comparisons) | Both priors, ROIs and camera JPEGs viewed. The adjacent-frequency fallback matches the wide fit, with both right directions visible and fine crossings still soft |
| [Scene-contour Bayer aggregation](query-contour-support.md#standing-gfx100s-comparisons) | Both cab priors and both ROIs were viewed. Right crops are visually close to the wide fit and crossings remain incomplete. Both left crops equal the parent |
| [Local weak-carrier support](query-phase-support.md#standing-gfx100s-comparisons) | Compact fits give less even right crossings. The deficit check looks like the wide fit under both priors. Both left crops return Corpus 100k, with fine reference crossings still weak |
| [Checked Bayer curvature](query-phase-curvature.md#standing-gfx100s-comparisons) | Independent Bayer groups support small right-cab center shifts under both priors. None of the four cab crops accepts curvature. Visual changes are slight and both references remain in the boards |
| [Sensor-anchored Bayer fits](query-frequency-consensus.md#standing-gfx100s-comparisons) | Right-cab diagonal families persist when median-pooled across nine placements. The worst shifted correction cosine rises to about 0.95 under both priors. Left crops match Corpus 100k and some right intersections remain soft |
| [Reserved Bayer query search](query-bayer-reserve.md#standing-gfx100s-comparisons) | Both directions become clearer on the right under both noise profiles with automatic local nominations. Some intersections remain soft or uneven. Both left crops match Corpus 100k. Both JPEG references viewed |
| [Narrow exterior RAW peaks](donor-peak-prominence.md#standing-gfx100s-comparisons) | Both left-cab bands have nearby exterior candidates but lose the final ranking. The right cab lacks two supporting tiles near either earlier peak. Both ROIs and priors were viewed. Crossings stay incomplete |
| [Local RAW support and exterior phase](green-gap-validation.md#standing-gfx100s-comparisons) | Automatic exterior frequencies barely change both ROIs. Previously measured cab RAW peaks make both directions visible on more of the right crop. Some crossings remain overly regular or incomplete. Both priors and JPEGs viewed |
| [Full-epoch scene run at update 12,000](scene-full-epoch.md#standing-gfx100s-at-update-12000) | Both ROIs, noise profiles and camera JPEGs viewed. Transferred conditioning retains more weak diagonals, with mottling and incomplete crossings in both arms |
| [Full-epoch scene run at update 10,000](scene-full-epoch.md#standing-gfx100s-at-update-10000) | Both ROIs, profiles and camera JPEGs reviewed. The transferred profile keeps faint right diagonals in both arms. Fine crossings remain incomplete |
| [Full-epoch scene run at update 7,500](scene-full-epoch.md#standing-gfx100s-at-update-7500) | Both ROIs, priors and camera JPEGs reviewed. Transferred noise retains weak right-cab directions with mottled paint and incomplete crossings |
| [Full-epoch scene run at update 5,000](scene-full-epoch.md#standing-gfx100s-at-update-5000) | Both arms and both profiles reviewed with the AHD and JPEG references. The transferred profile retains faint diagonal families, with mottled paint and incomplete crossings |
| [Full-epoch scene run at update 2,000](scene-full-epoch.md#standing-gfx100s-at-update-2000) | Both profiles, ROIs and their JPEG references viewed for the matched spatial and local-only checkpoints. The transferred profile retains weak diagonal texture, with incomplete crossings |
| [Green alias separation and exterior RAW](quincunx-green.md#standing-gfx100s-comparisons) | Both profiles, both ROIs and the separate JPEGs were viewed for both variants. Added modulation at original strength leaves fine junctions missing |
| [Native-green innovation](green-phase-innovation.md#standing-gfx100s-comparisons) | Both ROIs, both profiles and JPEGs viewed. Crossings stay incomplete with same-phase or native-green input smoothing |
| [Surrounding RAW strength](context-strength.md#standing-gfx100s-comparisons) | Both profiles and both native ROIs were viewed. The matched and mirrored views look alike. Fine crossings remain incomplete |
| [Weak-edge teacher and measured-step gate](weak-edge-distill.md#standing-gfx100s-comparisons) | Both cab ROIs, profiles and JPEG references viewed. The transferred profile preserves faint diagonal repeats. The fine crossings remain incomplete |
| [Paired native luminance correction](paired-luminance-detail.md#standing-gfx100s-comparisons) | Both ROIs, both noise priors, ISO100 AHD and both JPEGs were viewed. Guarded output remains close to the 100k parent, with soft diagonals, mottle and incomplete crossings |
| [Exact orientation averaging](paired-head-symmetry.md#standing-gfx100s-comparisons) | All four cab boards were viewed with both JPEGs and independent AHD. The result changes little at matched correction strength and the fine crossings remain incomplete |
| [Bayer innovation smoothing](paired-feedback-paths.md#standing-gfx100s-comparisons) | Uniform and directional smoothing leave both ROIs and priors close to the 100k parent. The independent AHD and both JPEGs were viewed. Fine crossings and background mottle remain |
| [Separate quiet smoothing](paired-flat-companion.md#standing-gfx100s-comparisons) | Three single-frame policies reviewed in both ROIs and profiles with the same references. Fine crossings and mottle remain |
| [Projected repeat endpoint](paired-shape-stability.md#standing-gfx100s-comparisons) | All three heads are viewed under both profiles with matched references. The fine diagonals remain faint and crossings incomplete |
| [Standard repeat endpoint](paired-repeat-stability.md#standing-gfx100s-comparisons) | Both weights and their ordinary control are viewed in both ROIs and priors. The fine crossings remain incomplete and background mottle persists |
| [V120 baseline](#v120-after-correcting-the-paired-data-mix) | Soft/irregular lattice, strongly affected by noise conditioning |
| [V131 endpoint](v131-endpoint-quality.md), [V132 endpoint](v132-endpoint-quality.md) | Both 20k reviews complete; no clear new fine crossings |
| [Matched2k whole-scene arms](whole-scene-context-native-review.md), [64-source follow-up](whole-scene-context-development64.md), [camera panels](whole-scene-context-camera-review.md) | Same endpoints/unchanged GFX pixels; both native ROIs/profiles/JPEGs viewed. Nominal erases mesh, nearby profile soft/incomplete; no convincing new crossings. Separate camera scores now complete, photos pending |
| [Corpus control10k midpoint](full-corpus-control10k-review.md) | Both native ROIs/profiles/JPEGs viewed against matched V120; nominal mesh mostly erased, nearby lattice soft/incomplete. No convincing new crossings; completed-horizon broad scores pending |
| [Execution/raw-EMA follow-up](training-execution-quality.md) | All77-step profiles and10k raw/EMA, both ROIs/profiles/JPEGs actually viewed. Fine nominal mesh still erased; nearby lattice incomplete. No convincing new crossings |
| [Completed corpus20k](full-corpus-control20k-review.md) | Both ROIs/profiles/JPEGs actually viewed against fresh matched V120. Nominal mesh largely erased; nearby soft/incomplete. No faithful new crossings. ADC-bin diagnostic bypasses these positive-noise images identically. [Full427 and fixed camera panels](full-corpus-control20k-primary.md) are complete |
| [Disjoint RAW direction guides](scene-wave-guides.md) | Both ROIs, profiles and JPEGs viewed. Some right query-only stripes suppressed, with stronger left diagonal modulation. Fine crossings remain unresolved |
| [RAW phase profiles](guided-phase-profiles.md) | Both ROIs, noise profiles and JPEGs viewed. Additional slight diagonal modulation with the richer profile. Fine crossings remain unresolved |
| [Phase-fit shrinkage](guided-phase-fit-shrinkage.md) | Both ROIs, noise profiles and JPEGs viewed. Correction is slightly smaller with shrinkage. Faint diagonals remain and the fine crossings are unresolved |
| [Pooled RAW support](fold-support-pooling.md) | Both ROIs, profiles and JPEGs viewed. Left diagonal modulation is somewhat stronger. Both sides still lack convincing added fine crossings |
| [Phase-profile agreement](phase-profile-agreement.md) | Both ROIs, profiles and JPEGs viewed. High agreement in both fitted directions, slight attenuation of modulation, crossings still incomplete |
| [Donor subharmonics](donor-subharmonics.md) | Both ROIs and profiles match the previous pooled result exactly. Both JPEG comparisons still show missing fine crossings |
| [Long schedule at 20k](full-corpus-long20k-native.md) | Matched V120 and short schedule, both ROIs/profiles/JPEGs viewed. Fine crossings are largely erased at nominal conditioning and soft or incomplete with the transferred profile |
| [Long schedule at 50k](full-corpus-long50k-native.md) | Both ROIs, profiles and JPEGs viewed. The transferred profile retains soft diagonal repeat structure. Fine crossings remain incomplete |
| [Long schedule at 86k](full-corpus-long86k-native.md#native-gfx100s-review) | Both ROIs, profiles and JPEGs viewed against V120 and 50k. Transferred conditioning reveals soft repeat structure, particularly on the right. Fine crossings remain incomplete. [All four ADC-bin modes](full-corpus-long86k-adc.md#standing-gfx-review) bypass the saved outputs exactly |
| [Full-corpus 100k endpoint](full-corpus-long100k.md#native-gfx100s-review) | Both ROIs, profiles and both camera JPEGs viewed against V120 and 86k. The transferred profile still gives more visible repeat modulation on the right, with incomplete crossings and little visible change from 86k |
| [Matched near-ADC continuation](near-adc-bridge-training.md#standing-gfx-scenes) | Both 800-update endpoints viewed alongside V120, 100k, the ISO100 AHD and both camera JPEGs for both ROIs and profiles. Changes are subtle and fine crossings remain incomplete. Fixed measurement corrections return those outputs exactly |
| [Isolated RAW line fit](isolated-raw-line.md#native-detail-and-standing-cameras) | No eligible isolated ridge in either cab ROI or noise profile. Both fits return the local-only 2k parent. All four boards retain both camera JPEGs and the independent AHD reference |
| [Multiple RAW line guides](multiple-raw-line-guides.md#standing-gfx100s-scenes) | Both searches leave the local-only 2k output unchanged inside both displayed cab crops under both noise profiles. The shoulder check rejects all cab proposals. All eight boards retain both JPEGs and the independent AHD reference |
| [Pooled local line evidence](weak-line-pooled-evidence.md#standing-gfx100s-checks) | Three pooled fits return the local-only 2k parent in all four cab views. The exterior shoulder check supplies no guide. Both JPEGs and AHD references remain on the boards |
| [Joint mesh phase](joint-mesh-phase.md#standing-gfx100s-checks) | Exterior phase checks reject all tested pairs. Both ROIs and noise priors retain the local-only 2k parent. Fine crossings remain incomplete |
| [Localized donor mesh](local-donor-mesh.md#standing-gfx100s-checks) | Both directions improve measured RAW prediction on the left and show a faint lattice under both priors. The right returns the local-only 2k parent. The AHD and JPEG references remain qualitative |
| [Crop-placement mesh review](local-mesh-stability.md#standing-gfx100s-crops) | Sensor-anchored checks and a median across 13 placements retain the left lattice under both priors. Fine crossings remain weak and sometimes overly regular. The right keeps the local-only 2k parent. Both JPEGs and ISO100 AHD were viewed |
| [Donor perspective and short support](local-mesh-projective.md#standing-gfx100s-review) | A wider RAW donor region finds no new qualifying tiles in the fine cab views. The short support visibly fades the left lattice under both priors. Both right views keep the local-only 2k parent |
| [Audited mesh gap support](local-mesh-gap-support.md#standing-gfx100s-review) | Crossed RAW predictions preserve all four wider-donor views. The final audit alone fades part of the left lattice under the transferred profile. Both JPEGs and the ISO100 AHD were viewed |
| [Distributed Bayer gap audit](local-mesh-distributed-audit.md#standing-gfx100s-review) | Both audit layouts agree pixel for pixel on both ROIs and noise profiles. The faint left lattice remains and right crossings are incomplete. Both JPEGs and the ISO100 AHD were viewed |
| [Adjacent RAW donors](donor-phase-transport.md#standing-gfx100s-review) | The right ROI gains visible crossings under both priors. Both directions improve withheld RAW prediction at all 13 placements. The left keeps its earlier result. ISO100 AHD and both JPEGs are qualitative references |
| [Smooth RAW support](smooth-mesh-support.md#standing-gfx100s-review) | Right-cab crossings persist with lower contrast in places. Applying the mask only to the rear correction changes the crop less. The column step replay preserves both left crops exactly |
| [Side-dependent step fit](mesh-step-continuity.md#standing-gfx100s-review) | Both noise profiles and ROIs reproduce the adjacent-donor outputs, preserving the recovered right crossings. Both camera JPEGs and independent ISO100 AHD were viewed |
| [Refined foreground-edge fit](mesh-refined-edge.md#standing-gfx100s-review) | All four crops reproduce the packaged adjacent-donor pixels. The recovered right crossings, weak left lattice and background mottle remain visible under both noise priors |
| [Finite RAW support](mesh-shrunk-footprint.md#standing-gfx100s-review) | Nominal left changes by 1.80 DN16 RMS with locally faint contrast. The two right views and the transferred left match the adjacent-donor pixels |
| [Pooled and elliptical gap audits](mesh-pooled-gap-evidence.md#standing-gfx100s-review) | The pooled reserve floor keeps both right views identical to adjacent donors. The wider ellipse slightly fades some right-cab modulation while both crossing directions remain visible. Both profiles and camera JPEGs were reviewed |
| [Averaged gap proposals](mesh-averaged-gap.md#standing-gfx100s-review) | Both means and the strength replay preserve the nominal right cab exactly. The transferred right is cut less by the quarter mean, while the refit fades parts of the left lattice |
| [Signed tint from nearby RAW](mesh-donor-tint.md#standing-gfx100s-review) | Both tint fits leave the four local-audit outputs pixel-identical. The right crops retain both visible directions and darker crossings remain faint |
| [Curved foreground and affine rear](mesh-gap-information.md#standing-gfx100s-review) | Both right directions remain visible. The joint nominal right cut is smaller than the straight-step cut. Left crops barely change and the weakest crossings remain soft |
| [Off-grid footprint refinement](mesh-refined-footprint.md#standing-gfx100s-review) | The refined mean softens weak rear repeats in the left crops, with its largest change under the nominal prior. Both right directions are visible. Fine crossings remain incomplete |
| [Tapered strength refit](mesh-tapered-strength.md#independent-noise-and-standing-photos) | The nominal right reproduces adjacent donors. Tapering reduces the slight cut on both left views and transferred right compared with the uniform refit. Fine crossings remain soft |
| [Expanded scene local-only 12k](expanded-scene-local12k.md#native-crops-and-standing-gfx-scenes) | Compared with its 100k parent and V120 under both priors. The transferred prior retains soft diagonals and the fine crossings remain incomplete. Both JPEGs and the independent AHD reference were viewed |
| [Expanded scene spatial 12k](expanded-scene-spatial12k.md#matched-development-and-standing-gfx-review) | Both 12k arms viewed with V120, 100k, the independent AHD and both JPEGs. Soft diagonal modulation persists under the transferred prior. Fine crossings remain incomplete across both ROIs and profiles |
| [Localized spatial 2,400](scene-local-contrast-2400.md#first-endpoint-standing-gfx-review) | Both ROIs, both priors and both JPEGs viewed with V120, Corpus 100k, spatial 12k and independent AHD. Transferred conditioning retains the most visible diagonals. Fine crossings remain incomplete |
| [Plain local 2,400](scene-local-contrast-2400.md#plain-local-control) | Both ROIs and priors viewed with localized spatial, Corpus 100k, V120, ISO100 AHD and both camera JPEGs. Transferred conditioning retains soft diagonals and the fine crossings remain incomplete |
| [Plain spatial 2,400](scene-local-contrast-2400.md#plain-spatial-standing-gfx-review) | Compared against the byte-matched plain local training arm on both ROIs and priors. The transferred prior shows more diagonals and crossings remain incomplete. ISO100 AHD and both camera JPEGs viewed |
| [Four matched 2,400-update arms](scene-local-contrast-2400.md#matched-standing-gfx-review) | The new localized local arm resembles the plain local crop on both sides and priors. Transferred conditioning retains some repeat structure. Fine crossings remain incomplete. ISO100 AHD and both camera JPEGs viewed |
| [Preview resolution comparison](scene-preview-scale.md#standing-gfx100s-checks) | Both spatial checkpoints were viewed at 1,024, 2,048 and 3,072 plus a resampled control on both ROIs and profiles. The transferred prior retains faint repeat detail and fine crossings remain incomplete. ISO100 AHD and both JPEGs viewed |
| [Disjoint RAW patch search](natural-raw-donor-evidence.md#standing-gfx100s-scenes) | A grid of row-separated nearby RAW patches fails the coarse correspondence check on both ROIs and priors. All four views retain Corpus 100k and incomplete fine crossings. Both JPEGs and independent ISO100 AHD were viewed |
| [Local wire transmission](mesh-background-transmission.md#standing-gfx100s-checks) | Local support softens a regular stripe on the nominal views. The adjacent-donor correction shows both directions more clearly and retains incomplete fine crossings. Both ROIs, priors, JPEGs and ISO100 AHD were viewed |
| [Near-ADC residual comparison](noisy-cfa-residual.md#both-standing-gfx100s-comparisons) | Both experimental noise-weighted corrections above 86k, both ROIs, both profiles and both JPEGs viewed. Slight added grain and no convincing new fine crossings. The bounded and [coarse color corrections](coarse-adc-color.md) bypass both profiles exactly |
| [Oriented RAW support](oriented-raw-support.md) | Both rectangular footprints reviewed on both ROIs and noise profiles. Subtle changes to diagonal modulation, with no convincing additional crossings |
| [Joint Bayer phase-profile evidence](joint-phase-profile-support.md) | Both joint gates, both ROIs and both profiles viewed with the two JPEGs. The strongest change is subtle diagonal modulation on the left at the transferred prior. Fine crossings remain unresolved |
| [Donor-selected waveform harmonics](donor-phase-support.md) | Both reduced bases, both ROIs and both profiles viewed with the two JPEGs. The donor fit reduces the correction on the right under both profiles. Fine crossings remain unresolved |
| [Post-validation RAW refits](phase-refit-delivery.md) | Both refits, both ROIs and both profiles viewed alongside both JPEGs. Weighting increases residual modulation on the left, with no convincing new fine crossings |
| [Bounded guide recentering](phase-guide-recenter.md) | Both ROIs and both profiles viewed with the two JPEGs. Subtle changes to the existing diagonals, with fine crossings still unresolved |
| [Edge exclusions during guide selection](phase-guide-edge-guard.md) | Neither width activates on the cab views. Both ROIs and profiles reproduce the unguarded result, with fine crossings still unresolved |
| [Shared RAW waveform](shared-phase-shape.md) | Both ROIs, profiles and JPEGs viewed. Modulation changes slightly, with the fine lattice still incomplete |
| [Disjoint-donor waveform](donor-waveform.md) | Both ROIs, profiles and JPEGs viewed for donor and scrambled shapes. Fine crossings remain incomplete |
| [Same-side validation](phase-edge-side.md) | No activation on either side or noise profile. Both variants reproduce the guarded cab views, and fine crossings remain incomplete |
| [Bright-side cross-edge validation](asymmetric-phase-evidence.md) | Both weights reproduce the existing cab views for both crop sides and profiles. Fine crossings remain incomplete |
| [RAW guide cross-check](phase-guide-crosscheck.md) | Both ROIs and profiles viewed with both JPEGs. The left stays identical to the guarded fit. The right changes slightly, with fine crossings still incomplete |
| [RAW phase drift](phase-drift.md) | All four cab ROIs/profile combinations reproduce the prior cross-check exactly. Fine crossings remain incomplete |
| [Measured donor geometry](donor-phase-geometry.md) | Neither adjacent donor passes the transfer checks under either profile. Both sides reproduce the guarded result, with incomplete crossings |
| [Opposing RAW donors](bracket-phase-geometry.md) | All vertical checks reproduce the guarded fit. The transferred-profile left crop changes subtly with horizontal donors, with fine crossings still incomplete |
| [Screened donor search](search-donor-geometry.md) | Both ROIs, profiles and JPEGs viewed. Left-side guide-added diagonal banding declines toward V120. Selected donors include foliage and train surfaces. Fine crossings remain incomplete |
| [Whole-frame donor ranking](screened-scene-donors.md) | Full-frame context shifts both left-cab brackets toward a patch with more visible mesh. The opposite donor still covers mostly train structure. The accepted carriers are coarse, with fine crossings still missing |
| [Appearance-first donor ranking](affinity-first-donors.md) | The transferred left pair contains mesh on both sides and fails the donor check for the proposed frequencies. The fallback restores old banding. The nominal left correction remains small and fine crossings remain incomplete. Both ROIs, profiles and JPEGs viewed |
| [Localized donor validation](localized-donor-validation.md#native-gfx100s-comparisons) | V120 fallback removes diagonal banding on the transferred left crop. A small correction remains on nominal left and fine crossings are still incomplete. Both native ROIs, profiles and JPEGs viewed |
| [Full-frame window ranking](scene-window-donors.md#native-gfx100s-review) | Both full-frame ranks reproduce V120 on three crops, with subtle changes on nominal right. The selected windows still include foliage and train body. Both ROIs, profiles and JPEGs viewed, with fine crossings incomplete |
| [Two-boundary query fit](query-rail-background.md#native-gfx100s-review) | With full-frame guides, all four cab crops reproduce V120. The spectral transferred-right correction also disappears. Both profiles, ROIs and JPEGs viewed, with no convincing new fine crossings |
| [Surface-constrained phase averages](surface-phase-aggregation.md#native-gfx100s-review) | The energy-capped estimates return both ROIs and profiles to V120. Tangent averaging with its own gate adds a small spectral correction on transferred right. The JPEG and ISO100 AHD reference crossings remain largely absent from the restorations |
| [Local phase bounds](local-phase-bounds.md#native-gfx100s-review) | Both local bounds return all four cab crops to exact V120. Both ROIs, profiles and JPEGs viewed, with no convincing new fine crossings |
| [Flexible query boundaries](flexible-query-edges.md#native-gfx100s-review) | Both flexible backgrounds return all four cab crops to exact V120. Both profiles, ROIs and JPEGs viewed, with no convincing new fine crossings |
| [Nested background screening](screened-query-edges.md#native-gfx100s-review) | All four native cab crops remain exact V120 at the nominal gate. The transferred-right spectral query changes slightly outside the crop. Both profiles, ROIs and JPEGs viewed, with fine crossings incomplete |
| [Cross-color validation](cross-colour-refit.md#native-gfx100s-review) | Both cross-color gates reproduce the conditioned V120 pixels in all four cab crops with both guide families. Both ROIs, profiles, ISO100 AHD and JPEGs viewed. Fine crossings remain incomplete |
| [Uniform fundamental fit](wire-envelopes.md#native-gfx100s-review) | Both guide families reproduce the conditioned V120 pixels in all four cab crops. Both profiles, ROIs, ISO100 AHD and JPEGs viewed, with fine crossings incomplete |
| [Reserved RAW footprints](reserved-wire-footprint.md#native-gfx100s-review) | Both confirmed arms reproduce V120 with either guide family in all four native cab crops. The lower-margin spectral arm changes nominal left by 0.0013 DN16 RMS. Both ROIs, profiles, AHD and JPEGs viewed, with fine crossings incomplete |
| [Eight-knot footprint transfer](scene-wire-footprint.md#native-gfx100s-review) | Both shapes and guide families reproduce V120 in all four native crops. The companion veto selects the uniform fit. Both profiles, ROIs, AHD and JPEGs viewed, with fine crossings incomplete |
| [Wider donor frequency bank](donor-frequency-bank.md#native-gfx100s-review) | All three policies reproduce the conditioned V120 pixels on both ROIs and profiles with both guide families. AHD and both JPEGs viewed. Fine crossings remain incomplete |
| [Shared perspective](shared-projective-phase.md#native-gfx100s-review) | Planar, shared and companion-only fits all reproduce conditioned V120 on both ROIs and profiles, with both guide families. AHD and both JPEGs viewed. Fine crossings remain incomplete |
| [Narrow wire profiles](finite-wire-profiles.md#native-gfx100s-review) | Compact profiles and the focused companion fit reproduce conditioned V120 on both native ROIs and profiles. AHD and both JPEGs viewed. Fine crossings remain incomplete |
| [Localized frequency search](localized-guide-frequency.md#native-gfx100s-review) | Fixed guides and both reserve searches match conditioned V120 on both native ROIs and profiles. AHD and both JPEGs viewed. Fine crossings remain incomplete |
| [Faint ADC follow-up](full427-faint-adc.md) | Positive-noise projection returns the earlier Corpus20k and V120 output on both ROIs and profiles, verified against the inputs underlying the retained boards |
| [50k ADC follow-up](full-corpus-long50k-native.md#calibrated-adc-follow-up) | The bin projection also bypasses the original 50k outputs exactly for both positive-noise profiles |
| [Fine-frequency proposals](fine-frequency-proposals.md) | Both directions more visible, with a purple/green grid and building artifacts |
| [Joint-color support](joint-fine-colour-support.md) | Reduced cab tint with lattice retained; extra synthetic weak response lost |
| [Fresh colored-wire test](coloured-fine-wire-benchmark.md) | Small gain almost entirely neutral; signed-color weak recovery remains missing |
| [A-only innovation validation](parent-innovation-validation.md) | Both ROIs, profiles and JPEGs viewed. Slight modulation changes retain a soft lattice with incomplete crossings |
| [Spatial preview intervention](scene-context-extent.md) | Both ROIs, profiles and JPEGs viewed. Near and distant context blurs change tones slightly. Fine crossings remain incomplete |
| [Trained scene spectral gain](scene-spectral-detail.md) | Both ROIs, noise profiles and JPEGs viewed. Changes from V120 are below 0.49 DN16 RMS with no convincing new fine crossings |
| [Spectral gain follow-up](scene-spectral-gain-headroom.md) | Both camera profiles and ROIs retain soft crossings under both retunings. JPEG references viewed alongside the same native crops |

The protected pair is **DSCF3842 ISO6400 / DSCF3835 ISO100 f/5.6**, with both
camera JPEGs. The separate reference differs in aperture, exposure and moving
subjects; it is **not exact GT**. These captures and siblings remain excluded
from training. Historical progress sections below are not current job status.
[Model choices](current-model.md) · [Main GFX scene](gfx-qualitative.md).

## Historical comparisons

## V142 crossed-line data1k: fine lattice remains unresolved

The [completed V142/native/48-flat report](v142-crossed-line-pilot.md) finds
modest faint/weak-band and noisy-flat spatial gains against matched V129,
without clear new real-lattice recovery. The nominal prior largely erases the
mesh; the unchanged nearby3879 prior retains weak diagonals. Fixed-frequency
output powers change in mixed directions, without establishing correct mesh
recovery. Coarse noisy-flat error remains5.08% above V120 and selected ADC-only
DC bias worsens.

Below: noisy Malvar → V120 → V129 → V142 → DSCF3842 ISO6400 camera JPEG →
independent DSCF3835 ISO100 AHD → ISO100 camera JPEG. Native160px cells share+4EV;
aperture, exposure time and camera processing differ. Both ISO100 comparators
are **not exact GT**. Both fixed priors are included in the
[complete four-board metadata](images/v142-crossed-line-v1/camera-JPEG/manifest.json).

![V142 left native fine mesh and camera JPEGs](images/v142-crossed-line-v1/camera-JPEG/mesh-profile3879-fine-green-mesh-left-JPEG-plus4EV.png)

![V142 right native fine mesh and camera JPEGs](images/v142-crossed-line-v1/camera-JPEG/mesh-profile3879-fine-green-mesh-right-JPEG-plus4EV.png)

## V141 gradient-loss1k: lattice remains weak

The [completed V141/native/48-flat report](v141-gradient-epsilon-pilot.md) finds
no clear new lattice recovery at either fixed conditioning. The nominal ISO6400
prior largely erases it; the unchanged nearby3879 profile retains weak diagonals.
The small faint-score recovery over matched V129 does not establish real-mesh
recovery. Noisy-flat coarse error stays near V129 and5.75% above V120.

Below: noisy Malvar → V120 → V129 → V141 → DSCF3842 camera JPEG → independent
DSCF3835 ISO100 AHD → ISO100 camera JPEG. All cells retain native160 pixels with
shared+4EV display. Camera processing, aperture and exposure differ; both
ISO100 comparators are **not exact GT**. Both profiles are included in the
[complete four-board metadata](images/v141-gradient-epsilon-v1/camera-JPEG/manifest.json).

![V141 left native fine mesh and camera JPEGs](images/v141-gradient-epsilon-v1/camera-JPEG/mesh-profile3879-fine-green-mesh-left-JPEG-plus4EV.png)

![V141 right native fine mesh and camera JPEGs](images/v141-gradient-epsilon-v1/camera-JPEG/mesh-profile3879-fine-green-mesh-right-JPEG-plus4EV.png)

## V140 standalone1k: still missing the fine lattice

The [completed V140/native/48-flat report](v140-standalone-pilot.md) shows no
clear new lattice recovery at either fixed conditioning. V140 stays visually
near V120; the nominal prior largely erases the mesh, and the unchanged nearby3879
profile retains weak diagonal texture. No obvious new flat-region splotches
appear on the measured support, with nearly unchanged coarse flat/sky variation.

Below: noisy Malvar → V120 → V137 → V140 → DSCF3842 camera JPEG → independent
DSCF3835 ISO100 AHD → ISO100 camera JPEG. All cells retain native160 pixels with
shared+4EV display; camera processing and capture aperture/exposure differ.
Both ISO100 comparators are **not exact GT**.
[All four boards/source ROIs/checkpoint/noise/display metadata](images/v140-standalone-v1/camera-JPEG/manifest.json).

![V140 left native fine mesh and camera JPEGs](images/v140-standalone-v1/camera-JPEG/mesh-profile3879-fine-green-mesh-left-JPEG-plus4EV.png)

![V140 right native fine mesh and camera JPEGs](images/v140-standalone-v1/camera-JPEG/mesh-profile3879-fine-green-mesh-right-JPEG-plus4EV.png)

**This additional real-capture case exposes missing weak detail and sensitivity
to noise conditioning.** With the nominal ISO6400 prior, V112, V114, V115 Small
and V117 largely erase the fine green lattice while retaining broad rails.
A fixed profile from nearby DSCF3879 makes more diagonal mesh texture visible in
V114 and V115, but the fine lattice remains much weaker than the reference.
RawNIND pre-upsampled keeps more directional texture under the nominal prior,
without clearly recovering the reference lattice.
The ISO6400 camera JPEG has very faint mesh amid grain; the separate ISO100
capture makes the physical structure much clearer. This remains an adverse case;
V120's corrected-paired-data continuation also shows no clear lattice-recovery
gain at matched conditioning.

The case pairs **DSCF3842 ISO6400** with **DSCF3835 ISO100**, taken 46 seconds
earlier. Both camera JPEGs are included.
The existing DSCF3879/3880 standing scene and its six regions remain in use.

The [V131/V132 spatial-detail trial](raw-spatial-training.md) queues both fixed
mesh profiles and both native160 regions, with this corrected DSCF3835 reference
and both camera JPEGs. [V1311k progress](v131-progress1000-quality.md) is now
actually viewed and measured below, with no clear new lattice recovery;
Both20k [V131](v131-endpoint-quality.md) and [V132](v132-endpoint-quality.md)
endpoints are now actually reviewed at both profiles/ROIs with both JPEGs;
fine crossings remain missing. The [native512 nuisance ablations](neural-nuisance-context512.md)
also retain these difficult views without new crossing recovery.

The [V137 conditioned-global review](v137-global-conditioned-quality.md) is
complete on these two profiles/regions with corrected DSCF3835 and all three
saved controls. Stronger memory adaptation does not produce clear new lattice
recovery; the native comparisons are below.

The [V120–V125 endpoint review queues](endpoint-quality-review.md) include both
fixed noise profiles and both native160 regions, reusing saved controls.
V120/V121 mesh review is complete below, with no clear V121 lattice-recovery
gain. V120's two saved predictions were adopted without rerunning it. V122/V123
final mesh review is complete below. A separate
[V1239k midpoint](#v123-at-9000-updates) is now measured with saved controls.
V124's [14k progress review](v124-progress14000.md) is complete; its original
20k control has completed and V125's original20k worker stopped at the memory reserve.
The [completed V12420k native check](#v124-at20k) and [V1256k progress](#v125-at6k)
are now measured; neither shows clear new lattice recovery.

[Fixed sources and coordinates](../configs/gfx-green-mesh-20231231.json) ·
[Native image metadata](images/gfx-green-mesh-20231231-v1/manifest.json) ·
[Completed native review and data checks](results/gfx-green-mesh-v1.json).

## V124 at20k

The [completed control's native check](v124-final20000-native.md) compares noisy
RAW/Malvar → V120 → V12414k → V1256k → V12420k → DSCF3842 ISO6400 JPEG →
corrected **DSCF3835 ISO100/AHD** → ISO100 JPEG. Native160px cells retain768px
contexts, shared+4EV and the same fixed inverse-sRGB/16×/sRGB JPEG display rule.

![V12420k left fine mesh with both camera JPEGs](images/v124-final20000-native-v1/fine-green-mesh-left-JPEG-plus4EV-comparison.png)

![V12420k right fine mesh with both camera JPEGs](images/v124-final20000-native-v1/fine-green-mesh-right-JPEG-plus4EV-comparison.png)

Nominal conditioning largely erases the mesh; the fixed nearby3879 profile
retains weak diagonals without clear new20k recovery:
[left](images/v124-final20000-native-v1/mesh-profile3879-fine-green-mesh-left-comparison.png),
[right](images/v124-final20000-native-v1/mesh-profile3879-fine-green-mesh-right-comparison.png).
Both profiles and regions are actually viewed. The nearby read variance is
1.0715704128646712e−6, matching the bound inputs. Separate ISO100/AHD/JPEGs
remain qualitative references, **not exact GT**; aperture/shutter/moving subjects
and camera processing differ. Originals/caches/holdouts remain preserved.
[Checkpoint/source/ROI/noise/display metadata](images/v124-final20000-native-v1/manifest-v1.json).
Completed training does not make this a full photo/camera/color/full-frame review;
the original matched endpoint pipeline remains queued.

## V125 at6k

The [latest progress review](v125-progress6000-quality.md) adds6k while reusing
V120 and V1252k/4k predictions. Columns: noisy RAW/Malvar → V120 → V1252k →
V1254k → V1256k → ISO6400 camera JPEG → corrected **DSCF3835 ISO100/AHD** →
ISO100 camera JPEG. Native160px cells retain fixed+4EV and768px contexts; both
JPEGs use the same inverse-sRGB/16×/sRGB display rule, without fitting.

![V1256k left mesh and both JPEGs](images/v125-progress6000-quality-v1/fine-green-mesh-left-JPEG-plus4EV-comparison.png)

![V1256k right mesh and both JPEGs](images/v125-progress6000-quality-v1/fine-green-mesh-right-JPEG-plus4EV-comparison.png)

Both nominal regions remain strongly softened. Nearby3879 conditioning reveals
weak diagonal lattice, without clear additional6k recovery:
[left](images/v125-progress6000-quality-v1/mesh-profile3879-fine-green-mesh-left-comparison.png),
[right](images/v125-progress6000-quality-v1/mesh-profile3879-fine-green-mesh-right-comparison.png).
Both profiles/regions are actually viewed. ISO100 differs in aperture, shutter
time and moving subjects; AHD and camera JPEGs are qualitative comparators,
**not exact GT**. The originals/caches and training holdouts are preserved.
[Checkpoint/source/ROI/noise/display metadata](images/v125-progress6000-quality-v1/manifest-v1.json).

<a id="v125-at4k"></a>
The [earlier4k comparison](v125-progress4000-quality.md#real-gfx-detail) and its
original images/receipts remain preserved.

## V125 at2k

The [V125 progress review](v125-progress2000-quality.md) uses the corrected
DSCF3842 ISO6400 / **DSCF3835 ISO100 f/5.6** pair and both camera JPEGs.
Columns: noisy RAW/Malvar → V120 nominal → V1252k/20k EMA nominal → ISO6400
camera JPEG → ISO100 AHD → ISO100 camera JPEG. Native160px cells share +4EV;
both JPEGs receive inverse sRGB →16× linear exposure →sRGB, with camera tone,
WB and sharpening retained. These are separate qualitative renderings, **not GT**.

![V125 left mesh and corrected ISO100 reference](images/v125-progress2000-quality-v1/fine-green-mesh-left-JPEG-plus4EV-comparison.png)

![V125 right mesh and corrected ISO100 reference](images/v125-progress2000-quality-v1/fine-green-mesh-right-JPEG-plus4EV-comparison.png)

Both nominal and fixed nearby3879 profiles were actually viewed. Nominal
restoration largely erases the lattice; nearby conditioning retains weak
irregular diagonals without clear new recovery:
[left](images/v125-progress2000-quality-v1/mesh-profile3879-fine-green-mesh-left-comparison.png),
[right](images/v125-progress2000-quality-v1/mesh-profile3879-fine-green-mesh-right-comparison.png).
The left blue point persists. ISO100 is46s earlier, with different aperture,
exposure time and moving subjects. Originals remain read-only, local caches
were reused and captures/JPEGs/siblings remain outside training.
[Source/ROI/checkpoint/noise/display metadata](images/v125-progress2000-quality-v1/manifest-v1.json).

## V131 retained1k progress

The [completed progress review](v131-progress1000-quality.md) uses
**DSCF3842 ISO6400 and corrected DSCF3835 ISO100 f/5.6**, with both camera JPEGs.
The ISO100 filename is
`2023-12-31-17-07-10_DSCF3835_51f913c3376f7335d5b5f8dede720c5c73ff15ce`.
It is46 seconds earlier and differs in aperture/exposure time/moving subjects;
the separate reference is **not exact GT**. The main DSCF3879/3880 scene remains
in use, and all captures/JPEGs/siblings stay outside training.

Columns: noisy RAW/Malvar → V120 nominal → V131 progress1k/20k nominal →
ISO6400 camera JPEG → ISO100 AHD → ISO100 camera JPEG. Cells contain native160px
pixels without resizing. RAW cells share the established+4EV, WB/matrix and
nominal shot`.00128`/read`6.5536e−6`; both JPEGs receive fixed+4EV through
inverse sRGB →16× linear exposure → sRGB. Camera WB, tone and sharpening still
differ, with no fitted exposure or pixelwise scoring.

![V131 left fine mesh and both camera JPEGs](images/v131-progress1000-quality-v1/fine-green-mesh-left-JPEG-plus4EV.png)

![V131 right fine mesh and both camera JPEGs](images/v131-progress1000-quality-v1/fine-green-mesh-right-JPEG-plus4EV.png)

Actual viewing finds faint mesh amid grain in the ISO6400 JPEG, while nominal
restoration largely erases it. Both restored methods retain weak irregular
diagonals with fixed nearby3879 shot`.0014635775921166604` and
read`1.0715704128646712e−6`, without clear new correct-lattice recovery. The
left blue point persists. Nearby comparisons:
[left](images/v131-progress1000-quality-v1/mesh-profile3879-fine-green-mesh-left-comparison.png),
[right](images/v131-progress1000-quality-v1/mesh-profile3879-fine-green-mesh-right-comparison.png).

The original unboosted JPEG boards remain
[left](images/v131-progress1000-quality-v1/fine-green-mesh-left-nativeJPEG.png) and
[right](images/v131-progress1000-quality-v1/fine-green-mesh-right-nativeJPEG.png).
Their dark ISO6400 cells do not substantiate a clear visibility judgment; the
fixed+4EV viewing receipt corrects that initial impression. Both variants are
preserved, with independently exact pixel checks and no new neural calls.
Two new RAW model forwards were already included in the original102-input
review. V131's original20k training continues; V120 remains the general choice.
[Source/ROI/all checkpoint hashes/profile/display metadata](images/v131-progress1000-quality-v1/manifest-v2.json).

## V137 conditioned-global pilot

The [completed matched1k review](v137-global-conditioned-quality.md) leaves the
fine lattice largely erased under nominal conditioning. The fixed nearby3879
profile retains weak irregular diagonal texture across all four methods,
without clear new correct-lattice recovery. Both regions/profiles were actually
viewed; the left blue point persists.

Columns: noisy → V120 → V1291k → V1361k → V1371k → independent **DSCF3835
ISO100/AHD reference, not GT**. Native160px cells share768px contexts, WB/matrix
and+4EV. Aperture, exposure time and moving subjects differ; the corrected ISO100
capture is46 seconds earlier. The main3879/3880 pair remains in use.

![V137 nominal fine mesh](images/v137-global-conditioned-quality-v1/mesh-nominal-fine-green-mesh-right-comparison.png)

![V137 fixed nearby-profile fine mesh](images/v137-global-conditioned-quality-v1/mesh-profile3879-fine-green-mesh-right-comparison.png)

Left regions: [nominal](images/v137-global-conditioned-quality-v1/mesh-nominal-fine-green-mesh-left-comparison.png) ·
[nearby](images/v137-global-conditioned-quality-v1/mesh-profile3879-fine-green-mesh-left-comparison.png).
Nominal shot/read are`.00128`/`6.5536e−6`; nearby are
`.0014635775921166604`/`1.0715704128646712e−6`. Exactly two new root/DINO forwards
within the102-input review reuse fixed inputs and all old predictions, with no
noise sweep, RAW decode or reference fit. Both camera JPEGs remain in the
standing comparison below. [Source/ROI/all checkpoint hashes/profile/display metadata](images/v137-global-conditioned-quality-v1/manifest.json).

## V136 global-attention pilot

The [completed matched1k review](v136-global-attention-quality.md) shows no clear
new lattice recovery. Nominal conditioning still largely erases the fine mesh;
the fixed nearby3879 profile retains weak irregular diagonal texture in all
three methods. Both regions/profiles were actually viewed; the left blue point
persists.

Columns: noisy → V120 → V1291k → V1361k → independent **DSCF3835 ISO100/AHD
reference, not GT**. Native160px cells share768px contexts, WB/matrix and+4EV.
The corrected ISO100 exposure is46 seconds before DSCF3842 ISO6400, with different
aperture, exposure time and moving subjects. The main3879/3880 pair remains in use.

![V136 nominal fine mesh](images/v136-global-attention-quality-v1/mesh-nominal-fine-green-mesh-right-comparison.png)

![V136 fixed nearby-profile fine mesh](images/v136-global-attention-quality-v1/mesh-profile3879-fine-green-mesh-right-comparison.png)

Left regions: [nominal](images/v136-global-attention-quality-v1/mesh-nominal-fine-green-mesh-left-comparison.png) ·
[nearby profile](images/v136-global-attention-quality-v1/mesh-profile3879-fine-green-mesh-left-comparison.png).
Nominal shot/read are`.00128`/`6.5536e−6`; nearby are
`.0014635775921166604`/`1.0715704128646712e−6`.
Exactly two new root/DINO forwards within the102-input review reuse both fixed
inputs and all old predictions. No RAW decoding, conditioning sweep or reference
fitting occurs. Both camera JPEGs remain available in the standing comparison
below. [Source/ROI/checkpoint/profile/display metadata](images/v136-global-attention-quality-v1/manifest.json).

<a id="v124-at-14000-updates"></a>
The [earlier14k progress comparison](v124-progress14000.md) and original images/
receipts remain preserved; its full four-CFA scores differ from the RGGB subset
in the newer20k native check.

## V122/V123 completed frequency trial

The [completed20k trial](v122-v123-quality.md) leaves the fine lattice mostly
erased under nominal conditioning. The nearby3879 profile retains weak irregular
directional texture, without a clear new recovery. Both regions and profiles
were actually viewed. Four new endpoint root/encoder forwards used the existing
cached inputs; five control predictions were reused. No RAW decoding, noise
generation or profile fitting occurred.

Columns: ISO6400 camera JPEG → noisy Malvar → nominal prediction → nearby-profile
prediction → independent **DSCF3835 ISO100/AHD, not GT** → ISO100 camera JPEG.
Native160px cells share768px contexts,+4EV and WB/matrix. Aperture, exposure time
and moving subjects differ. The main DSCF3879/3880 pair remains in use.

![V122 fine mesh under both profiles](images/v122-v123-quality-v1/V122-fine-green-mesh-right.png)

![V123 fine mesh under both profiles](images/v122-v123-quality-v1/V123-fine-green-mesh-right.png)

Left regions: [V122](images/v122-v123-quality-v1/V122-fine-green-mesh-left.png) ·
[V123](images/v122-v123-quality-v1/V123-fine-green-mesh-left.png).
Independent float64 display auditing checks1,843,200 RGB channels; only four
differ by one DN8 at FP32 rounding boundaries. No real-reference PSNR is used.
[Source/ROI/checkpoint/profile/display metadata](images/v122-v123-quality-v1/manifest.json).

## V130 FP32 training pilot

The [completed matched1,000-update precision trial](training-precision-pilot.md)
still mostly erases the fine lattice under nominal conditioning. The nearby3879
profile leaves weak irregular diagonal texture, without a clear improvement
over V129. Both regions/profiles were actually inspected. Native160px columns:
noisy → V120 → V129 BF16 → V130 FP32 → independent **DSCF3835 ISO100 reference,
not GT**. Shared768px contexts, WB/matrix,+4EV and fixed conditioning; no resizing.

![V130 nominal left mesh](images/v130-fp32-pilot-quality-v1/mesh-nominal-fine-green-mesh-left-comparison.png)

![V130 nominal right mesh](images/v130-fp32-pilot-quality-v1/mesh-nominal-fine-green-mesh-right-comparison.png)

![V130 nearby-profile left mesh](images/v130-fp32-pilot-quality-v1/mesh-profile3879-fine-green-mesh-left-comparison.png)

![V130 nearby-profile right mesh](images/v130-fp32-pilot-quality-v1/mesh-profile3879-fine-green-mesh-right-comparison.png)

[Source/ROI/checkpoint/noise/display metadata](images/v130-fp32-pilot-quality-v1/manifest.json).
The corrected reference is DSCF3835,46 seconds earlier,ISO100 f/5.6; exposure,
aperture and moving subjects differ. The main DSCF3879/3880 pair remains in use.
Small measured gains on the separate [faint-ADC panel](faint-adc-precision.md)
do not visibly resolve this real-capture weakness.

## V129 curated-data pilot

The [completed1,000-update data pilot](reviewed-detail-training-pilot.md) still
mostly erases the fine lattice under the nominal profile. The nearby3879 profile
retains weak, irregular directional texture without a clear improvement over
V126. Both regions/profiles were actually inspected. Native160px columns:
noisy → V120 → V126 → V129 → independent **DSCF3835 ISO100 reference, not GT**.
Shared768px contexts, WB/matrix,+4EV and fixed profile; no pixel resizing.

![V129 nominal left mesh](images/v129-data-pilot-quality-v1/mesh-nominal-fine-green-mesh-left-comparison.png)

![V129 nominal right mesh](images/v129-data-pilot-quality-v1/mesh-nominal-fine-green-mesh-right-comparison.png)

![V129 nearby-profile left mesh](images/v129-data-pilot-quality-v1/mesh-profile3879-fine-green-mesh-left-comparison.png)

![V129 nearby-profile right mesh](images/v129-data-pilot-quality-v1/mesh-profile3879-fine-green-mesh-right-comparison.png)

[Source/ROI/checkpoint/noise/display metadata](images/v129-data-pilot-quality-v1/manifest.json).
The [completed FP32 training trial](training-precision-pilot.md) reuses these
saved BF16-control predictions. The ISO100 aperture/exposure and moving subjects differ.

## V128 feature-loss pilot

The [completed1,000-update feature-loss pilot](v128-feature-pilot-quality.md)
shows no useful new fine-lattice recovery. Both regions were actually inspected
under both profiles. Columns: noisy → V120 → V126 control → V128 → independent
**DSCF3835 ISO100 reference, not GT**. Native160 pixels share +4EV,768px contexts,
WB/matrix and fixed conditioning. The originals and camera JPEGs stay unchanged.

![V128 right mesh at the nominal profile](images/v128-feature-pilot-quality-v1/mesh-nominal-fine-green-mesh-right-comparison.png)

![V128 right mesh at the fixed nearby profile](images/v128-feature-pilot-quality-v1/mesh-profile3879-fine-green-mesh-right-comparison.png)

Nominal conditioning still mostly erases the mesh; the nearby profile leaves
weak/irregular diagonal texture. Left-region views:
[nominal](images/v128-feature-pilot-quality-v1/mesh-nominal-fine-green-mesh-left-comparison.png) ·
[nearby profile](images/v128-feature-pilot-quality-v1/mesh-profile3879-fine-green-mesh-left-comparison.png).
[Source/ROI/checkpoint/profile/display metadata](images/v128-feature-pilot-quality-v1/manifest.json).

## V126/V127 shadow-data pilot

**The completed matched1,000-update shadow pilot does not clearly recover the
fine green lattice.** Both regions were actually viewed under both fixed
profiles. Columns: noisy → V120 → V126 control → V127 shadow arm → independent
DSCF3835 ISO100 AHD reference, **not GT**. The native160px cells share +4EV (×16)
display, coordinates, WB/matrix and768px context. Original cached RAFs and both
camera JPEGs remain unchanged and outside training.

![V126/V127 right mesh at the fixed nominal profile](images/reviewed-shadow-pilot-quality-v1/V127-mesh-nominal-fine-green-mesh-right-comparison.png)

![V126/V127 right mesh at the fixed nearby-DSCF3879 profile](images/reviewed-shadow-pilot-quality-v1/V127-mesh-profile3879-fine-green-mesh-right-comparison.png)

Nominal conditioning still largely erases the lattice; the nearby profile leaves
weak, irregular diagonal texture. The left blue point remains. Left-region
boards: [nominal](images/reviewed-shadow-pilot-quality-v1/V127-mesh-nominal-fine-green-mesh-left-comparison.png) ·
[nearby profile](images/reviewed-shadow-pilot-quality-v1/V127-mesh-profile3879-fine-green-mesh-left-comparison.png).
The two fixed priors and ROI coordinates remain those documented below.
[Completed metrics, material GT triplets and independent checks](reviewed-shadow-pilot-quality.md) ·
[Exact checkpoint/source/ROI/noise/display metadata](images/reviewed-shadow-pilot-quality-v1/manifest.json).

## V123 at 9,000 updates

**The V1239k EMA shows no clear fine-lattice recovery gain under either fixed
profile.** Both native160 regions were viewed, using two new768px contexts and
saved V115/V119/V120 controls. Nominal conditioning largely erases the mesh;
the nearby-DSCF3879 profile reveals more diagonal texture but leaves the fine
lattice weak and irregular. The blue point remains. Full20k results are now
[published](v122-v123-quality.md).

Right mesh: noisy → V115 → V119 → V120 → V1239k EMA → independent DSCF3835
ISO100 AHD reference, **not GT**. Display +4EV (×16), shared WB/matrix, fixed
nearby profile; native crop pixels are not resized.

![V123 midpoint mesh, matched nearby-capture conditioning](images/v123-mid9000-v1/mesh-profile3879-fine-green-mesh-right-comparison.png)

![V123 midpoint noisy, restored and independent ISO100 reference](images/v123-mid9000-v1/mesh-profile3879-fine-green-mesh-right-triplet.png)

[Both profiles, both regions and material GT triplets](v123-midpoint-quality.md) ·
[Checkpoint/input/profile/ROI and verification](results/v123-mid9000-quality-pilot-v1.json).
The corrected pair is DSCF3842 ISO6400 / **DSCF3835 ISO100 f/5.6**. The main
DSCF3879/3880 scene remains in use; neither independent low-ISO capture is GT.

## V120 after correcting the paired-data mix

**V120 shows no clear fine-lattice recovery gain over V115 or V119 under either
fixed profile.** The completed20,000-update Small model restores the corrected
32-group paired set while keeping V119's Commons cohort and six photographic
regions. The nominal prior still largely erases the mesh. The nearby profile
reveals more diagonal texture, particularly on the right, but the lattice stays
soft, irregular and much weaker than the independent ISO100 reference. The blue
point remains. This case supplies no overall model ranking. The
[primary, main-scene and complete-frame V120/V121 comparisons](v120-v121-primary.md)
were complete when this historical V120 recommendation was recorded. [Current model choice](current-model.md)

Columns below are camera JPEG, noisy Malvar, V115 Small, V119, V120, independent
ISO100 AHD and ISO100 camera JPEG. Top/bottom rows use the nominal/nearby profiles
listed below. Every cell is a native160×160 crop with the same +4EV display.
Both ISO100 columns are **qualitative references, not exact GT**.

![Left mesh: V115, V119 and V120 at both fixed profiles](images/v120-green-mesh-v1/V115-V119-V120-fine-green-mesh-left-4EV.png)

![Right mesh: identical coordinates and display across the three models](images/v120-green-mesh-v1/V115-V119-V120-fine-green-mesh-right-4EV.png)

The two nearby-profile noisy/V120/independent-reference triplets retain native
pixels and the same display transform:

![V120 left: noisy, restored and separate ISO100 reference](images/v120-green-mesh-v1/triplets/crop-5438260ed93da07a.png)

![V120 right: noisy, restored and separate ISO100 reference](images/v120-green-mesh-v1/triplets/crop-852e1aa94ac42810.png)

The checkpoint SHA256 is
`a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`.
Exactly two new CPU IEEE-FP32 root/encoder forwards used the existing768px
context at B1; five selected parent/RawNIND predictions were reused. There was
no new RAW decode, noise generation, profile search or optimizer update.
Context coordinates are `[600,6260,768,768]`; local left/right ROIs are
`[206,229,160,160]` and `[426,189,160,160]`. Originals stayed read-only and cached.

Independent NumPy64 display arithmetic checks2,150,400 channel values in the
28 matched cells: ten differ by one DN8 from FP32 rendering; all others match.
Sixteen shared camera/noisy/reference control cells and all six triplet cells
match exactly. The actual frozen reuse path forbids model construction/calls
and reproduces the two +2EV and two +4EV boards and two triplets byte-for-byte.
The later family review checks the completed checkpoint hash before adopting
these V120 predictions and runs only V121's two new mesh forwards.

[Source/ROI/checkpoint/noise/display metadata](images/v120-green-mesh-v1/manifest.json) ·
[Execution, actual viewing, pixel verification and queue adoption](results/v120-green-mesh-v1.json) ·
[Completed training evidence](paired32-weak-detail-training.md).

## V121 after adding the fourteen-region bank

**V121 shows no clear fine-lattice recovery gain over V120 at either matched
profile.** Its original20k run uses the cleaner90787-source/fourteen-region
cohort at the same5% conditional-photo ROI quota. Nominal conditioning still
largely erases the mesh. The nearby profile exposes more diagonals, but fine
structure remains weak, soft and irregular; the left blue point persists.
This specific material-bank intervention has not solved the adverse capture.

V121 checkpoint SHA256:
`40fb6369064aaf82d513728110a6823ed72be50e79394988303c392b3a02f077`.
Two new CPU-FP32 root/encoder forwards completed, once per fixed profile.
Both V120 predictions and all five selected old controls were reused. There was
no new RAW/noise/optimizer work. Input, source, ROI and display are the same as
V120 above. Both ISO100 columns remain **independent references, not exact GT**.

![V121 left mesh at nominal and nearby conditioning, native160 and shared+4EV](images/v120-v121-review-v1/V121-fine-green-mesh-left-4EV.png)

![V121 right mesh under the same fixed operators and display](images/v120-v121-review-v1/V121-fine-green-mesh-right-4EV.png)

[Left native noisy/V121/independent-reference triplet](images/v120-v121-review-v1/V121-fine-green-mesh-left-triplet.png) ·
[Right triplet](images/v120-v121-review-v1/V121-fine-green-mesh-right-triplet.png) ·
[Source/ROI/checkpoint/conditioning/display metadata](images/v120-v121-review-v1/manifest.json) ·
[Completed review and independent native-pixel checks](results/v120-v121-native-review-v1.json).
Independent NumPy64 arithmetic matches921,598 of921,600 V121 board channels
exactly; two differ by one DN8 at FP32 rendering boundaries. Published PNGs
are byte-identical to the actually viewed outputs.

## V119 after cleaned-data training

V119 completed its original 20,000 updates from V115 Small on 90,791 cleaned
Commons sources and the expanded paired set. On this case it **does not clearly
recover more fine lattice than V115 at the same conditioning**. The nearby
profile reveals more diagonal texture than the nominal prior, as it does for
the parents; weak, soft and irregular mesh, grain/detail ambiguity and the blue
point remain. Cleaning plus this continuation has not solved this failure.
Its [complete numerical and main GFX review](v119-quality.md) documents a photo
gain over V115 alongside known-camera and ADC-color regressions; this mesh
observation alone does not establish an overall quality ranking.

The endpoint checkpoint is
`b3c0d43264c6ad8446dd930aafa337298e4690d0d08f2967824f03ecd844f427`.
Only two new CPU FP32 forwards were needed, one per fixed profile. All seven
earlier nominal/nearby-profile controls are reused, with no new RAW decode,
noise generation or control inference. The same noisy observation, coordinates
and display transforms apply. The nominal and nearby coefficients are listed
in the next section. These remain 768px context comparisons.

![V119 left mesh: nominal and nearby conditioning with the same camera controls](images/v119-green-mesh-v1/V119-fine-green-mesh-left-4EV.png)

![V119 right mesh, identical native160 coordinates and +4EV display](images/v119-green-mesh-v1/V119-fine-green-mesh-right-4EV.png)

The two native noisy/V119/independent-reference triplets below use the fixed
nearby profile and the same +4EV display. DSCF3835 remains a separate-aperture,
separate-time qualitative reference, **not exact GT**.

![V119 left: noisy, restored and independent ISO100 reference](images/v119-green-mesh-v1/triplets/crop-402acb1a6059987f.png)

![V119 right: noisy, restored and independent ISO100 reference](images/v119-green-mesh-v1/triplets/crop-795173216ecceaff.png)

Matched method boards: [V114/V115/V119 with the nearby profile, +2EV](images/v119-green-mesh-v1/profile3879-comparison-2EV.png) ·
[all nominal controls and V119, +2EV](images/v119-green-mesh-v1/nominal-comparison-2EV.png).
[Sources/ROI/checkpoint/noise/display metadata](images/v119-green-mesh-v1/manifest.json) ·
[Completed review, failure preservation and independent pixel checks](results/v119-green-mesh-v1.json).
Independent NumPy arithmetic reproduces all 36 matched-profile board cells exactly;
all 18 triplet cells match their boards. Four parent-control PNGs remain
byte-identical to the earlier actually viewed publication.

## Fixed nearby-capture profile

The [measured-green spectral diagnostic](green-phase-spectrum.md) finds strong
matching diagonal peaks in both RAW green phases, with much less power in the
saved V115/V119 outputs at those frequencies. It supports the visible detail
loss without establishing exact recovery, a safe correction or a GT-based score.
It uses the same retained nearby-profile arrays, with no new model inference.

The same V114 and V115 checkpoints were each run once more on the stored 768px
RAW context with one unchanged **DSCF3879 ISO6400 input-only profile**. It was
already recorded on October 17, before this mesh case. No coefficient sweep or
reference/output fitting was performed. The nominal predictions are reused.

| Conditioning | Shot | Read variance |
| --- | ---: | ---: |
| Generic ISO6400 prior | .00128 | 6.5536e-6 |
| Fixed nearby DSCF3879 profile | .0014635775921166604 | 1.0715704128646712e-6 |

This changes the physical profile, including a higher shot term and lower read
term; it is not a uniform strength multiplier. All observed RAW values, WB,
matrix, CFA geometry, ROI/reference/JPEG pixels and checkpoint bytes are identical.
Only the coefficients and their variance map change. The latter's median ratio
to the nominal map is .6344 in this context.

The two **native 160px** rows below share **+4EV display**. Columns: ISO6400 camera
JPEG, noisy Malvar, V114 nominal, V114 nearby profile, independent ISO100 AHD,
ISO100 camera JPEG. Neither ISO100 column is exact GT.

![Left mesh: fixed V114 checkpoint with nominal and nearby-capture profiles](images/gfx-green-mesh-profile-transfer-v1/V114-fine-green-mesh-left-4EV.png)

![Right mesh: the same matched V114 operators](images/gfx-green-mesh-profile-transfer-v1/V114-fine-green-mesh-right-4EV.png)

Both V114 and V115 show more diagonal structure, especially in the right crop.
The mesh remains soft, weak and irregular; grain/detail ambiguity and the small
blue point remain. This is a useful qualitative improvement in conditioning,
without establishing accurate lattice recovery or broad model superiority.

V115 matched comparisons: [left](images/gfx-green-mesh-profile-transfer-v1/V115-fine-green-mesh-left-4EV.png) ·
[right](images/gfx-green-mesh-profile-transfer-v1/V115-fine-green-mesh-right-4EV.png).
Native noisy/denoised/independent-reference triplets:
[V114 left](images/gfx-green-mesh-profile-transfer-v1/triplets/crop-4d11d77a521a9cc0.png) ·
[right](images/gfx-green-mesh-profile-transfer-v1/triplets/crop-8bcc58b8b6da3dc8.png) ·
[V115 left](images/gfx-green-mesh-profile-transfer-v1/triplets/crop-cc155f6f0840d134.png) ·
[right](images/gfx-green-mesh-profile-transfer-v1/triplets/crop-abe369d2868bd951.png).

The archived full-image DSCF3842 Haar bins have median absolute relative variance
mismatch of 15.56% with the nominal prior and .98% with the fixed nearby profile.
An [ADC-floor correction](noise-calibration-fit-support.md) additionally allows
valid negative read-noise samples in the actual mesh context: accepted patches
rise 51→2,134. Their median mismatches are 69.38%/5.81%, respectively. These are
input-only consistency diagnostics, not known camera-noise errors. The context's
intensity span is only .004957, so it remains correctly rejected for separate
shot/read fitting. Texture, correlation and selection can bias these statistics;
the transferred profile is not dedicated flat/dark calibration.

[Prospective plan, execution, actual review and independent audit](results/gfx-green-mesh-profile-transfer-v1.json) ·
[Source/ROI/checkpoint/conditioning/display metadata](images/gfx-green-mesh-profile-transfer-v1/manifest.json).
Exactly two new root/DINO forwards were executed, CPU FP32, with zero new RAW
decodes, noisy observations or training. Rendering forbids neural module calls.
Independent NumPy display arithmetic reproduces all 24 board cells exactly;
all 12 triplet cells equal their board counterparts. No full-frame, speed or
pixelwise quality claim is made.

## Nominal-prior controls

Columns: ISO6400 camera JPEG, noisy Malvar, V112, V114, V115 Small, V117,
RawNIND pre-upsampled, independent ISO100 AHD, ISO100 camera JPEG. Each cell is
an unchanged **160×160 native crop**, with shared **+2EV display**. Camera JPEGs
have their own tone, sharpening, denoising and geometric processing. The ISO100
images are independent qualitative references, **not exact GT**. No pixelwise
quality score is computed.

![Two native green-mesh regions, all fixed methods and camera JPEG controls](images/gfx-green-mesh-20231231-v1/comparison-2EV.png)

V114 noisy/restored/independent-reference triplets at the same native coordinates:

![V114 left mesh, noisy and independent ISO100 reference](images/gfx-green-mesh-20231231-v1/V114-left.png)

![V114 right mesh, noisy and independent ISO100 reference](images/gfx-green-mesh-20231231-v1/V114-right.png)

[V112 left](images/gfx-green-mesh-20231231-v1/V112-left.png) ·
[right](images/gfx-green-mesh-20231231-v1/V112-right.png) ·
[Small left](images/gfx-green-mesh-20231231-v1/V115-left.png) ·
[right](images/gfx-green-mesh-20231231-v1/V115-right.png) ·
[V117 left](images/gfx-green-mesh-20231231-v1/V117-left.png) ·
[right](images/gfx-green-mesh-20231231-v1/V117-right.png).
The model differences are small here; the large gap to the independent
ISO100 lattice should not be mistaken for an aperture-matched scoring result.

The README examples use the same retained predictions with **+4EV display** to
show these dark regions more clearly. Every panel receives the same additional
linear display gain; neither noise conditioning nor restoration is recomputed.
Camera JPEGs are decoded from sRGB before that gain. Their original camera
rendering still differs from the RAW display pipeline.

![Brighter left mesh: camera JPEG, noisy Malvar, V112, V114 and ISO100 camera reference](images/gfx-green-mesh-20231231-v1/fine-green-mesh-left-4EV.png)

![Brighter right mesh with the same columns](images/gfx-green-mesh-20231231-v1/fine-green-mesh-right-4EV.png)

## Capture and protocol

| Capture | ISO | Aperture | Shutter | Local capture time |
| --- | ---: | ---: | --- | --- |
| [Calibrated Quality with joint CA](comparisons/celebration/README.md#standing-scene-review) | Both cab sides and both profiles are shown with Fast, Quality, the ISO 100 render and both JPEGs. Diagonal traces remain stronger on the right. Many crossings visible at ISO 100 still disappear. [Native board](results/ca-corpus-v1/cab.png) |
| DSCF3842 | 6400 | f/1.7 | 1/300s | 2023-12-31 17:07:56 |
| DSCF3835 | 100 | f/5.6 | 2.5s | 2023-12-31 17:07:10 |

Both use the GFX100S and GF55mmF1.7. The low-ISO exposure differs in aperture,
depth of field, motion and time. Original RAWs and camera JPEGs remain read-only;
the local cache avoids further source-drive reads. The earlier cached noisy
RAF is reused, with the reference RAF and both JPEGs cached under
`.cache/gfx-green-mesh-20231231/`.

The RAW context is `[600,6260,768,768]`. The two noisy RAW regions start at
`[806,6489]` and `[1026,6449]`; the independent RAW reference uses a one-pixel
left translation. JPEG field matching requires larger offsets: about 46 pixels
horizontally in this part of the frame. Input-only coarse area8 correlation
followed by native integer translation selects coordinates. Coarse binning is
only for registration analysis. The displayed pixels are never resized or warped;
residual lens/rendering differences remain.

The original nominal comparison gives all five RAW methods the same signed
black-subtracted/white-normalized observation, RGGB geometry, noisy-capture WB/matrix and nominal ISO6400 prior:
**shot .00128, read variance 6.5536e-6**. This is a disclosed generic sensor prior,
not measured camera calibration. The existing DSCF3842 input-only fit was
unreliable because of insufficient intensity span. Restoration parameters are
fixed before viewing outputs. The reference uses LibRaw AHD camera RGB calibrated
only to its own RAW capture.

The original five-method run is a **768px context comparison**, with one CPU
IEEE-FP32 forward for each of the five methods and four DINO forwards. It is separate
from the complete102MP standing-scene restorations. All predictions are retained
as FP32 arrays, and future checkpoint additions can reuse these controls without
new control inference. A retained-output integration check forbids model loading
and module calls while reproducing all ten triplets and the full board exactly.
The additional completed V119 endpoint comparison is above.

Preparation saves decoded context intermediates before alignment. Its `--decoded`
option reuses those bound intermediates for alignment-only follow-ups without
RAW re-decoding. Executed sources, input bindings and experiment receipts remain
preserved with the saved predictions.

## Held-out status

DSCF3835 and DSCF3842 identifiers are blocked even without camera metadata.
Their RAW and JPEG hashes join the protected captures; the entire GFX100S
2023-12-31 family remains excluded. The three actual V119 input manifests contain
neither these capture filenames nor their source hashes. The new case changes
no training source, recipe, checkpoint or existing evaluation queue.

A registration that reserves one green lattice for measurement finds 55.1% mean raw modulation on the nominal left cab's second diagonal. The circular-pupil decoder retains 28.4% and the 32k PSF decoder retains 22.2% there. The two individual noise intervals are broad. [Independent green photosites, registered amplitudes and uncertainty](comparisons/unified-frame/photographic-response.md#how-much-of-each-wire-is-measured-on-an-independently-aligned-green-lattice)

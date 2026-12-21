# Platform review map through Stage 2

**Archived December 20, 2026.** Status statements describe the individual reviews at the time of writing. See the [current overview](../gfx-qualitative.md) and [Unified comparisons](../comparisons/unified-stage2/README.md).

The Stage 1B +20k and 80k CPU FP32 replays both preserve the large platform diamonds with rough openings. Building braces and leaf tips still merge. Overcast-sky high-pass RMS measures 7.54 and 7.46 DN16 respectively. [Both checkpoints and the independent ISO 100 reference](../results/native-nafnet-warm-corpus-v2-020000/platform-cpu/platform.png) · [Interim review](../results/native-nafnet-warm-corpus-v2-020000/review.md)

At 80k, warm NAFNet retains the large platform fence diamonds. Their openings look rougher than Quality, and colored specks remain in the overcast sky. Sky high-pass RMS is 7.49 DN16 versus 0.33 for Quality. [DSCF3879/3880 board](../results/native-nafnet-warm-080000/platform.png) · [80k review](../results/native-nafnet-warm-080000/report.md)

Warm NAFNet at 2k preserves more platform wire crossings and has a smoother overcast sky than the two-block hybrid at the same update. The matched board includes the 10k warm hybrid, independent ISO 100 capture, both camera JPEGs, foliage and the building. [Native platform](../results/native-bakeoff-triage/fixed/platform.png) · [Photo, cab and IFC review](../comparisons/unified-frame/native-bakeoff-triage.md)

Overcast-sky high-pass RMS for the one-block warm NAF-X falls from 145.2 DN16 at 500 updates to 87.6 at 2,000. Color grain persists in the sky and the small building braces remain soft. [Matched native platform](../results/native-nafx-warm-002000/ochanomizu/platform.png) · [2,000-update native review](../comparisons/unified-frame/native-nafx-2000.md)

At 500 updates the warm NAFNet and NAF-X have 14.6 and 145.2 DN16 of high-pass variation in the overcast sky, compared with 2.2 for circular-pupil. NAFNet softens the small braces and leaf tips. NAF-X retains visible color grain. [Matched native platform](../results/v11-backbone-gate0/ochanomizu-warm-000500/platform.png) · [Exact-target and IFC review](../comparisons/unified-frame/native-optimizer.md#matched-500-update-checkpoints)

At 500 updates the asinh NAFNet sky measures 13.9 DN16 and the two-block NAF-X sky measures 141.5 DN16. NAFNet smooths away brace openings while the hybrid retains color grain across the wall. [Tanh and asinh](../results/v11-backbone-gate0/ochanomizu-naf-range-000500/platform.png) · [One and two hybrid blocks](../results/v11-backbone-gate0/ochanomizu-hybrid-depth-000500/platform.png)

At 150 updates, the warm-start NAFNet reduces platform sky high-pass RMS to 65 DN16, versus 267 for warm NAF-X and 2.2 for circular-pupil. On the same sky, changing the NAFNet tail to asinh gives 87 DN16 and adding a second shallow NAF-X block gives 265 DN16. Each board includes the building, foliage and chain-link fence. [Warm starts](../comparisons/unified-frame/native-optimizer.md#nafnet-and-naf-x-at-150-updates) · [Tanh and asinh](../results/v11-backbone-gate0/ochanomizu-naf-range-000150/platform.png) · [One and two blocks](../results/v11-backbone-gate0/ochanomizu-hybrid-depth-000150/platform.png)

At 150 updates, the three local native backbones show colored noise in the platform sky, fence and foliage. Circular-pupil produces the cleaner standing comparison. [Native station board and training progress](../comparisons/unified-frame/native-backbones.md#ochanomizu-at-150-updates)

The 6,000-update crossed Bayer decoder keeps the overcast sky smooth and leaves dark points inside the platform fence. Distilling narrower channels sharpens the plaque but introduces chroma mottling on the exact Handorf façade. The fixed rank-four transfer retains a smooth sky and dark points inside the station fence. The two local conditioning fits make only small changes to the station and sky. [Native station, plaque, other cameras and exact targets](../comparisons/unified-frame/single-decoder-comparison.md) · [Exposure and green conditioning](../comparisons/unified-frame/local-green-conditioning.md)

The 32k PSF continuation preserves the smooth overcast station sky. Fine foliage and thin braces remain soft, and dark points persist inside chain-link openings. [Registered station, both cab profiles and exact photographic targets](../comparisons/unified-frame/optical-teacher-controls.md#psf-initialization-32k)

The photographic and covariance fits retain a visually smooth sky in DSCF3879. Dark depressions at the chain-link crossings persist. The independent flat and strand-ending tests distinguish these models even where this sky looks similar. [Photograph-trained models, both station scenes and quantitative controls](../comparisons/unified-frame/photographic-transfer.md) · [24k camera and optical-teacher comparisons](../comparisons/unified-frame/optical-teacher-controls.md)

The three-window spectral test retained identical overcast-sky display values. The platform fence still has dark dimpled openings. [Native platform and exact-target comparisons](../comparisons/unified-frame/material-partition.md#three-spectral-windows-on-the-same-raw-exposure)

Both internal-threshold fits retain smooth overcast sky and the existing dark pits in the chain-link fence. Fine leaves remain softer than the ISO 100 capture. [Both profiles, native images and independent references](../comparisons/unified-frame/cfa-and-photographic-readouts.md#can-internal-activation-thresholds-separate-noise-from-detail)

The photograph-trained model, woven 16k and physical-camera 20k retain smooth station sky and dark dimpled fence openings. The distant structural braces remain soft. [Photographic fit](../comparisons/unified-frame/cfa-and-photographic-readouts.md) · [Woven and physical-camera continuations](../comparisons/unified-frame/optical-teacher-controls.md)

The circular-aperture fit, independent-teacher 12k and differential-photo 16k retain smooth overcast sky. Dark dimpled openings remain visible in the larger platform fence. [Optical fit](../comparisons/unified-frame/shared-decoder.md#training-the-decoder-on-circular-pupil-images) · [Independent-read endpoints](../comparisons/unified-frame/optical-teacher-controls.md)

The layerwise mixture and the 2,500-update full continuation keep the overcast platform sky smooth. Both leave dark spots in the larger chain-link openings and merge fine foliage tips. [Shared decoder study and fixed native targets](../comparisons/unified-frame/shared-decoder.md)

Both 384-update output fits keep the overcast sky smooth. Dark diamonds remain inside the chain-link fence. The new 12k radiance-mean model and the 16k repeat-fitted convolution also preserve the structural edge and soften narrow foliage tips. [Two-arm station, sky and actual wire comparisons](../comparisons/unified-frame/material-partition.md) · [Radiance and repeat controls](../comparisons/unified-frame/optical-teacher-controls.md)

The calibrated 16.8k decoder's two TensorRT Fourier implementations give the same displayed overcast sky. I checked both native cab and station crops, the IFC sky and its bright lettering at all three conditioning levels. The largest display difference is at an ISO 700 helipad stroke. [Fixed-set numerical and visual comparison](../comparisons/unified-frame/optical-response.md#fourier-synthesis-on-the-registered-102-mp-export)

The transported read origin, increased decoder rate at 12k, differential-photo supervision at 12k and longer camera training at 28k preserve a smooth station sky. The foliage lacks the fine edge separation of the ISO 100 exposure. Each model still puts dark shapes in open fence diamonds. [Registered observations and endpoint comparisons](../comparisons/unified-frame/optical-teacher-controls.md#native-detail-and-noise)

The 12k joint optical model was reviewed on both standing GFX pairs and each fixed IFC prior. It preserves more of the right cab lattice than Quality, loses the weak left diagonal below the bar and leaves dark patches inside the broader station fence. The V7-teacher and orientation-teacher 12k controls also leave dark interiors in the station fence. [V7 teacher](../results/frame-teacher-12000/platform.png) · [Orientation teacher](../results/orientation-teacher-12000/platform.png) [Camera teacher endpoints](../comparisons/unified-frame/optical-teacher-controls.md) · [Native 102 MP grid comparison](../comparisons/unified-frame/optical-response.md#end-to-end-runtime-of-the-joint-12k-checkpoint)

The full-sensor CA study replays the packaged unified and paired-lens 2k models with per-exposure radial calibration. [Captures and conditioning](../comparisons/unified-frame/full-sensor-registration.md#captures-negative-controls-and-runtime) The paired 2k signed-interpolation control also covers both fences, both cab profiles, the IFC lamp and open sky. [Native review](../comparisons/unified-frame/signed-interpolation.md#highlights-and-fine-structures)

[Fast and Quality crops from the sky correction study](../comparisons/smooth-sky/platform.png) · [Fixed-set review and settings](../comparisons/smooth-sky/README.md#detail-checks) · [0.2.2 replay](../comparisons/clipped-lights/README.md#fixed-set-replay)

**December 6 review archive.** This page retains checkpoint-specific
historical boards. The following comparisons cover the models named in each report.

- The [four-checkpoint average, continuous 16k, teacher-projection 12k, PSF initialization 12k and measured optical kernel](../comparisons/unified-frame/optical-teacher-controls.md#native-detail-and-noise) keep an even overcast sky and soften fine leaf tips. Dark diamonds appear inside several fence cells. [Continuous 16k](../results/continuous-long-16000/platform.png) · [Projected teacher](../results/projected-teacher-12000/platform.png)
- [Camera-source 16k, paired sharp targets 12k and calibrated lens presence 12k](../comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) retain a smooth overcast sky. Dark diamonds persist in the larger fence, and individual foliage tips soften. [16k station crop](../results/source-radiance-16000/platform.png) · [12k paired targets](../results/identifiable-psf-12000/platform.png) · [Calibrated lens presence](../results/blind-presence-12000/platform.png)
- [Continuous 12k, block-color 10k, independent readouts 4k and blind optics 12k](../comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) retain the larger fence outlines with false dark shapes in several cells. [12k platform](../results/continuous-long-12000/platform.png) · [Packed 7.5k platform with visible color speckling](../results/packed-camera-anchor-7500/platform.png)
- [Continuous sensor noise, optical teaching and edge-profile training](../comparisons/unified-frame/sensor-training-controls.md#native-bayer-detail) show dark shapes inside several fence cells and soft leaf tips. The overcast sky stays even. [10k platform](../results/continuous-long-10000/platform.png) · [8.8k profile fit](../results/profile-psf-8800/platform.png)
- [Repeat exposures, subpixel translations and fitted optics](../comparisons/unified-frame/photo-variance-phase.md#native-detail-and-false-texture) preserve an even overcast sky. Dark shapes recur in open cells of the larger fence and the finest leaf edges soften. [Variance 4k](../results/repeat-variance-4000/platform.png) · [Translation 6k](../results/phase-exposures-6000/platform.png) · [Optical fit 8.8k](../results/psf-channel-8800/platform.png)
- [Camera sampling and photographic materials](../comparisons/unified-frame/source-sampling.md) preserve an even overcast sky. The [6k camera model](../results/source-radiance-6000/platform.png), [8k camera model](../results/source-radiance-8000/platform.png), [photographic surfaces](../results/photographic-surfaces-6000/platform.png) and [noise-floor control](../results/local-risk-floor-4000/platform.png) darken some open fence cells and merge individual leaves.
- At 8k the paired-optics sky stays even. Read likelihood and optical conditioning also preserve the sky, but all three darken some open fence cells. [Paired optics](../results/paired-lens-8000/platform.png) · [Read likelihood](../results/read-likelihood-2000/platform.png) · [Optical encoder](../results/optical-encoder-4000/platform.png) · [Native review](../comparisons/unified-frame/camera-trajectory.md)
- Occlusion and balanced training retain an even overcast sky and add dark diamonds inside the larger fence. The packed proximal model adds grain on the façade and foliage. [Occluded](../results/occluded-transfer-2000/platform.png) · [Balanced](../results/balanced-tasks-2000/platform.png) · [Green-reference](../results/green-spectrum-8000/platform.png) · [Packed](../results/packed-prox-7500/platform.png) · [Review](../comparisons/unified-frame/training-controls.md)
- The paired 2k and color 2.5k decoders retain building brackets and an even sky, but darken interiors of the platform fence. Packed 15k adds surface grain. [Paired](../results/paired-lens-2000/platform.png) · [Color](../results/color-risk-2500/platform.png) · [Packed](../results/packed-sensor-15000/platform.png) · [Scores and inspection](../comparisons/unified-frame/paired-optics.md)

- The coupled 2,500-update attention model retains the station fence and smooth sky. The IFC rim fades under stronger conditioning. [Platform](../results/native-frame-coupled-host-2500/platform.png) · [Native review](../comparisons/unified-frame/native-attention.md#matched-camera-noise-training)
- The packed 7,500-update control leaves dark specks in the sky, grain on the fence and soft leaf interiors. [Station crops](../results/packed-parent-7500/platform.png) · [Evaluation](../comparisons/unified-frame/native-sensor.md#complete-panels-for-the-matched-packed-control)
- The 2,500-update native attention warm start retains the main platform fence and smooth overcast sky. Small truss openings and leaf interiors stay soft. [Platform comparison](../results/native-frame-warm-2500/platform.png) · [Full native review](../comparisons/unified-frame/native-attention.md)

- The 64k green-spectrum model preserves the platform fence diamonds, building outlines and smooth overcast sky. Faint cab crossings remain incomplete. [Native platform](../results/unified-frame-spectrum-v9/platform.png) · [Matched attention and spectrum ablation](../comparisons/unified-frame/spectrum.md)

- The 64,000-update attention model retains the platform fence and support outlines. The cab has stronger right-hand diagonals, with few crossings on the darker left surface. [Native platform](../results/unified-frame-v7/platform.png) · [Sensor-frame report](../comparisons/unified-frame/README.md#completed-a100-run)

- The 13,000-update material branch retains the larger fence diamonds against a smooth overcast sky. Its foliage is softer than the separate f/5.6 ISO 100 exposure. [Matched training experiment](../comparisons/unified-frame/factorial.md#registered-native-crops) · [Native platform crops](../results/unified-frame-factorial-v8/platform.png)

- **Camera calibration and input likelihood.** The 7k projection retains the larger diamonds, building brackets and an even sky. The 1.5k wide carrier restores fine cab wires but produces extra dark texture inside the larger fence cells. [Native 7k platform](../results/calibrated-camera-7000/platform.png) · [Full review](../comparisons/unified-frame/read-likelihood.md)
- **Wide spectral input and learned proximal update.** Both recover the coarse fence. The 500-update spectral model keeps the overcast sky even and the truss visible, with some dark fence cells. The proximal model is visibly grainy on all four crops. The [2.5k camera projection](../results/camera-stem-2500/platform.png) preserves the larger diamonds and a generally smooth sky, with softer foliage. [Spectral platform](../results/linear-spectrum-500/platform.png) · [Proximal platform](../results/prox-only-7500/platform.png) · [Review](../comparisons/unified-frame/carrier-and-proximal.md)

- **Standalone signed-GAT restoration.** The ordinary training and physical-material control differ visibly on smooth sky and the surface behind the platform fence. [DRUNet-scale review](../comparisons/unified-physics/README.md#registered-comparisons)

- **Single-pass optical readout and joint decoder.** Across the registered overcast sky both differ from Quality by less than 0.03 display code RMS at +2 EV. Both preserve coarse fence diagonals and leaf outlines. Fine bracket openings are softer than the independent ISO 100 frame. [Optical readout](../results/ca-optical-inverse-v1/platform.png) · [Joint decoder](../results/ca-optical-joint-v1/platform.png) · [Matched interventions and settings](../comparisons/ca-optical-inverse/README.md)

- **Boundary-aware Spectral CA** keeps the overcast sky within 0.0275 display code RMS of Quality. It reduces alternating dark holes in the coarse fence compared with the released spectral model. The smallest building braces remain soft. [Native platform comparison](../results/spectral-ca-boundary-v1/platform.png) · [Full optical and artifact review](../comparisons/spectral-boundary/README.md)

- **Four Spectral CA support models.** The overcast sky stays even across the four retrains. Spatial support darkens some coarse fence cells. Directional support reduces these dark openings. Chromatic support produces colored variation in the mesh. Leaf shading and the bracket openings stay close to Quality. [Chromatic and directional platform comparison](../results/spectral-ca-chromatic-v5/platform.png) · [Local and spatial comparison](../results/spectral-ca-context-v3/platform.png) · [Matched artifact controls](../comparisons/spectral-support/README.md)

- **Spectral CA** recovers more coarse-fence contrast, although some of its openings alternate in darkness. On the released endpoint the overcast sky differs from Quality by 0.040 display code RMS. The comparison includes the building brackets, leaves and independent ISO 100 frame. [Released model, parent and platform references](../results/spectral-ca-measured-v1/platform.png) · [Results and training](../comparisons/spectral-ca/README.md)

- **Direct CA** preserves coarse diamonds but leaves more broken wires, colored clouding in the overcast sky and mottling at the building brackets and leaves. Quality is cleaner at these settings. [Standalone endpoint and settings](../comparisons/direct-ca/README.md#general-denoising-and-standing-scenes) · [Native platform board](../results/direct-ca-v1/platform.png)

- [Calibrated Quality on the platform](../comparisons/celebration/README.md#standing-scene-review) preserves the coarse diamonds, smooth overcast sky and leaf shading. The fine bracket openings remain softer than in the ISO 100 reference. [Native board](../results/ca-corpus-v1/platform.png)

- [Platform and cab fences at the same station](../comparisons/fence-replay.md) compares the released modes with darktable, RawNIND, V37 and V112 at the original platform coordinates.

- [Native 100k, mixed 1472/16 export](../native-corpus-budget.md#real-camera-review) has an even sky and connected coarse diamonds. Several bracket openings survive. The fence background and foliage remain coarser than full Corpus.

- [Completed native Corpus 100k EMA](../native-corpus-100k.md#completed-100000-update-retrain) preserves connected coarse diamonds, foliage outlines and several building-bracket openings. Mottling persists behind the fence and the plain sky retains a faint cast.

- [Native Corpus 50k EMA](../native-corpus-100k.md#update-50000) keeps the coarse fence diamonds and improves the building-bracket openings. The foliage and background remain mottled. A faint cast remains in the plain sky. [Flat shading and residual grain suppression](../native-corpus-grain.md#update-50000) produce a smoother sky. [Bounded wire fitting](../native-corpus-mesh.md#real-captures-and-runtime) preserved all four displayed panels.

- [Native Corpus 18k EMA](../native-corpus-100k.md#update-18000) retains the coarse diamonds and several building-bracket openings. Foliage edges separate against a grainy background and the sky retains a faint cast. [A residual grain comparison](../native-corpus-grain.md#faint-texture-and-false-crossings) covers these same four ROIs with both deployment corrections.

- [Native Corpus 5k EMA](../native-corpus-100k.md#update-5000) shows coarse wire diamonds and foliage against a mottled background. Fine building bracket openings remain weak. The [taper and shading correction](../native-corpus-deployment.md#tile-seams-and-flat-shading) reduces sky green RMS from 15.43 to 2.82 DN16.

- The [native Corpus 1k training checkpoint](../native-corpus-100k.md#real-captures-at-update-1000) preserves coarse fence directions. The building and foliage show more mottling than full Corpus, and the sky has faint color patches. [Flat shading](../native-corpus-100k.md#correcting-flat-shading-within-the-export-budget) lowers sky green RMS to 3.85 DN16. The other three display crops match the uncorrected checkpoint.

- [Packed, FP8, multiscale and flow](../packed-unfolded-review.md#native-capture-review) compare all four platform regions against Corpus. Building wires weaken, leaves pick up colored noise and the multiscale sky retains low-frequency variation.
- [Fast Corpus 100k TIFF export](../fast-scene-102.md#standing-gfx100s-review) keeps the sky smooth and the coarse diamonds legible. Foliage and fine building wires soften.

- [Corpus 100k with scene detail](../scene-detail.md#standing-gfx100s-review) reduces detrended green RMS in the overcast sky from 3.96 to 0.80 DN16. The building wires and coarse fence diamonds remain visible. Leaf interiors are still soft.

- [Full-frame tile readback on V120 and Corpus](../gb10-tile-readback.md#standing-gfx-comparisons) reproduced the displayed sky, building, foliage and chain-link pixels at 512/native and 1152/adaptive.
- [Adaptive DINO previews on V120 and Corpus 100k](../gb10-adaptive-preview.md#standing-gfx-comparisons) retain smooth sky and coarse fence diamonds at 512 and 1152 pixels. Leaf clusters remain softer than the independent ISO100 exposure.

- [Fused Malvar interpolation on V120 and Corpus 100k](../gb10-malvar.md#standing-gfx-checks) reproduces all four native platform views at both tile sizes, including softened foliage and the coarse fence diamonds.

- [Native region export on V120 and Corpus](../sensor-roi.md#standing-gfx-checks) reproduces all four platform TIFF crops at both tile sizes and the partly clipped lamp with the correction enabled.

- [Compact Bayer inputs on V120 and Corpus 100k](../gb10-bayer-inputs.md#standing-gfx-comparisons) reproduce every platform TIFF sample at 512 and 1152 pixels. The coarse diamonds remain visible and fine foliage stays soft.

- [Partial clipping on V120 and Corpus](../partial-clipping.md#standing-gfx-comparisons) preserves all four established display crops. The largest-change window on the platform contains a pale violet lamp.

- [FP16 encoder on V120 and Corpus 100k](../gb10-encoder-precision.md#standing-gfx-comparisons) compares both 512 and 1152-pixel full-frame TIFFs. Sky, foliage and coarse fence look similar. Larger camera-linear differences occur near bright lights.

- [GB10 export on V120 and Corpus 100k](../gb10-export.md#standing-gfx-comparisons) reproduces every channel in both 1152-pixel TIFFs and previews. The four native platform views match their published display pixels.

- [512 and 1152-pixel tiles on V120 and Corpus 100k](../gb10-tile-geometry.md#standing-gfx-comparisons) preserve smooth sky and the main fence pattern. Larger tiles change leaf outlines and soften some thin crossings.

- [Neutral highlights on V120 and Corpus 100k](../neutral-highlights.md#standing-gfx-comparisons) makes bright sign lettering paler at −2 EV. The four fixed main crops look similar after auto-headroom TIFF quantization.

- [ADC-only detail on V120 and Corpus 100k](../adc-detail.md#standing-gfx-comparisons) reproduced every stored RGB16 code of each nominal ISO6400 DSCF3879 frame.

- [V120 residual block removal](../v120-residual-depth.md#102-mp-speed-and-standing-gfx-comparisons) keeps coarse fence crossings but shifts foliage color.

- [V120](../v120-tensorrt.md#standing-gfx-scenes) and [Corpus 100k TensorRT FP16](../v120-tensorrt.md#corpus-100k) change the four DSCF3879 native views by at most one displayed code. The largest linear differences occur on bright signage for V120 and a platform lamp for Corpus 100k. The [specialized FP32 projection](../v120-tensorrt.md#faster-fp32-measurement-projection) and the [fused RGB input and output](../drunet-output-speed.md#standing-gfx-comparisons) reproduce both compiled TIFFs exactly.

- [Corpus 100k and V120 clipped-tile inference](../clipped-context.md#standing-gfx-scenes) preserves the four ordinary standing views. No DSCF3879 tile qualifies for the bypass.

- [V120 linear TIFF headroom](../v120-linear-headroom.md#full-frame-and-standing-gfx-checks) preserves bright sign gradients on the two-stop exposure pullback. The four standing ×4 crops look similar across export scales. [Decoded DNGs](../dng-headroom.md#full-frame-gfx100s-and-cab-mesh) reproduce the auto TIFF crops exactly.

- [V120 FP16 and highlight guard](../v120-guarded-precision.md#standing-gfx-comparisons) covers the four native full-frame ROIs and the largest precision differences at the neon sign and rail.

- [Along-wire pooling on Local 50k](../detail-phase-pooling.md#standing-gfx100s-comparisons) keeps the sky identical to the parent and coarse fence crossings connected.

- [Measured weak-wire amplitude](../detail-phase-amplitude.md#standing-gfx100s-comparisons) reproduces the Local 50k sky at both strengths. At the lock the measured allowance matches the existing coarse-fence correction, with connected crossings.

- [Multiple wide Bayer nominations](../detail-phase-shortlist.md#standing-gfx100s-comparisons) produces the nominal sky exactly at both strengths. The calibrated continuation check changes the coarse fence by 1.840 DN16 RGB RMS and keeps its crossings connected.

- [Validated wide Bayer nominations](../detail-crossfit-phase.md#standing-gfx100s-comparisons) produces the Local 50k sky exactly at both strengths and changes the coarse fence by 4.770 DN16 RGB RMS at the calibrated strength. Crossings stay connected.

- [Wider Bayer frequency nomination](../detail-wide-phase.md#standing-gfx100s-comparisons) changes sky by 0.223 DN16 and the coarse fence by 1.118 DN16 RGB RMS at the harmonic-aware lock. The sky remains visually smooth and the coarse crossings stay connected.

- [Reserved Bayer phase for weak-wire routing](../detail-phase-routing.md#standing-gfx100s-comparisons) returns the nominal sky exactly at both doses. The calibrated local check changes the coarse fence by 1.163 DN16 RGB RMS and keeps its crossings connected.

- [Shared-target and continuing-wire gains](../detail-shared-oracle.md#standing-gfx100s-comparisons) changes sky by 0.038 DN16 and coarse fence by 0.139 DN16 RGB RMS at the shared lock. Sky stays smooth, coarse crossings stay connected and building and foliage look nearly identical to Local 50k.

- [Weak-wire gain training](../detail-wire-gate.md#standing-gfx100s-comparisons) returns Local 50k at the calibration locks. At full diagnostic strength the higher-weight head changes sky by 0.379 DN16 and the coarse fence by 2.828 DN16 RGB RMS. Sky stays smooth and coarse crossings stay connected.

- [Weak-wire proposal headroom](../detail-directional-proposal.md#standing-gfx100s-comparisons) changes sky by 0.014 DN16 and coarse fence by 0.483 DN16 RGB RMS above the earlier Bayer blend. Sky remains smooth and coarse crossings stay connected.

- [Bayer routing across contrast levels](../detail-regime-router.md#standing-gfx100s-comparisons) changes sky by 0.153 DN16 and the coarse fence by 1.735 DN16 RGB RMS above Local 50k. Native sky stays smooth and coarse crossings are connected.

- [Weak-detail training across redraws](../detail-redraw-gate.md#standing-gfx100s-comparisons) changes the sky by 0.260 DN16 RGB RMS above Local 50k. The sky still looks smooth, foliage gains subtle definition and the coarse crossings remain connected.

- [Direct weak-detail response](../direct-detail-response.md#standing-gfx100s-comparisons) leaves the sky pixel-identical to Local 50k. Foliage and coarse fence change by 5.989 and 7.605 DN16 RGB RMS, with subtle sharpening and continuous coarse crossings.

- [Trained exterior scene gate](../scene-detail-selector.md#standing-gfx100s-comparisons) changes sky by 0.010 DN16 RGB RMS and coarse fence by 2.783 DN16 above Local 50k. Building and foliage change subtly and the coarse crossings stay connected.

- [Color evidence for connected gaps](../cfa-gap-support.md#standing-gfx100s-comparisons) returns the regional refit on sky, building and foliage. The locked color fit changes the coarse fence by 1.432 DN16 RGB RMS and retains connected crossings.

- [Connected gap support](../junction-occlusion.md#standing-gfx100s-comparisons) returns the regional refit on sky, building and foliage above Local 50k and Corpus 100k. On the coarse fence the connected affine change is 2.373 and 2.471 DN16 RGB RMS respectively, with continuous crossings.

- [Independent phase selection](../adaptive-junction-phase.md#standing-gfx100s-comparisons) returns the regional refit on sky, building and foliage. The selected affine phase changes the coarse fence by 0.775 DN16 RGB RMS and keeps connected crossings.

- [Spatial junction phase](../spatial-junction-phase.md#standing-gfx100s-comparisons) reproduces the regional refit on sky, building and foliage. The curved test changes the coarse fence by 0.80 DN16 RGB RMS and preserves its intersections.

- [Regional junction refit](../junction-regional-refit.md#standing-gfx100s-comparisons) reproduces the checked sideband on sky, building and foliage. The coarse fence retains its connected crossings.

- [Context-conditioned detail retention](../context-conditioned-detail.md#standing-gfx100s-comparisons) keeps the sky smooth and coarse crossings connected with the bounded gate. The low-variance branch leaves visible sky grain and building texture.

- [Red and blue evidence for junctions](../cfa-junction-phase.md#standing-gfx100s-comparisons) reproduces the green-only sky, building and foliage. The coarse fence retains its connected crossings.

- [Local wire check for a junction sideband](../local-junction-support.md#standing-gfx100s-comparisons) leaves sky, building and foliage at masked internal phase. The coarse fence keeps connected crossings and gains a small change in modulation.

- [Masked internal phase](../local-internal-phase.md#standing-gfx100s-comparisons) retains smooth sky and reproduces station-capped phase on the building, foliage and connected coarse fence.

- [Station-capped phase](../local-replicated-phase.md#standing-gfx100s-comparisons) retains the smooth sky, building, foliage and connected coarse fence of nearby phase.

- [Independent phase with ambiguous rank](../local-unranked-phase.md#standing-gfx100s-comparisons) reproduces the smooth sky, building, foliage and connected coarse fence of nearby phase.

- [Nearby RAW phase fallback](../local-near-phase.md#standing-gfx100s-comparisons) returns Local 50k for sky, building and foliage. The eligible distant fit on the coarse fence keeps its connected crossings.
- [Weak phase contrast](../local-weak-contrast.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The coarse fence keeps connected crossings and changes by 4.601 DN16 RGB RMS from the combined check, versus 4.596 for the fixed phase guard.
- [Curved phase transport](../local-curved-phase-transport.md#standing-gfx100s-comparisons) returns Local 50k for sky, building and foliage. The coarse fence changes by 4.70 DN16 RGB RMS versus combined and keeps its crossings.
- [Exterior phase guard](../local-phase-extent.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The eligible coarse fence changes by 4.60 DN16 RGB RMS from the combined check and keeps its crossings.
- [Local support for the weak correction](../local-weak-support.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The donor color check changes the coarse fence by 4.22 DN16 RGB RMS versus the combined check and retains connected crossings.
- [Separate fit for the weaker direction](../local-conditional-posterior.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The coarse fence changes 4.74 DN16 RGB RMS versus the combined check and retains connected crossings.
- [Ring phase prior](../local-bayer-presence.md#standing-gfx100s-comparisons) returns Local 50k in sky, building and foliage. The coarse fence changes 6.82 DN16 RGB RMS versus the combined check and retains connected crossings.
- [Noise-weighted Bayer validation](../cfa-predictive-covariance.md#standing-gfx100s-comparisons) reproduces the local conditional output on all four main crops, with smooth sky and the same coarse crossings.
- [Whole-frame graph routes](../scene-geodesic-donors.md#native-gfx100s-review) reproduce V120 in the sky, building and foliage, and reproduce endpoint ranking on the coarse fence. The cost-matched straight route introduces visible building bands.
- [Spatial color phase from Bayer samples](../cfa-relative-phase.md#standing-gfx100s-comparisons) preserves sky, building and foliage. The wider held color comparison changes the coarse fence by 2.28 DN16 RGB RMS and retains visible intersections.
- [Directional signed Bayer color](../cfa-directional-chroma.md#standing-gfx100s-comparisons) reproduces the local conditional fit across sky, building, foliage and coarse fence.
- [Held red/blue channel checks](../cfa-signed-color-delivery.md#standing-gfx100s-comparisons) reproduce the regional color fit in all four main regions, retaining coarse fence intersections and smooth sky.
- [Regional Bayer color phase](../cfa-regional-phase.md#standing-gfx100s-comparisons) preserves the coarse fence intersections. Sky, foliage and building are pixel-identical to the green-only pooled fit.
- [Bayer phase across colors](../cfa-phase-sharing.md#standing-gfx100s-comparisons) keeps the sky, building and foliage pixel-identical to the green-only fit. The coarse fence keeps connected intersections.
- [Pooling Bayer phase for the weaker direction](../local-pooled-carrier.md#standing-gfx100s-comparisons) keeps the coarse crossings and changes that crop by 0.54 DN16 RGB RMS versus fixed combined.
- [Spatially varying carrier phase](../local-carrier-envelope.md#standing-gfx100s-comparisons) keeps the coarse intersections and the Local 50k sky, building and foliage pixels.
- [Learned gains on Bayer-supported carriers](../local-bayer-gain.md#standing-gfx100s-comparisons) retain the coarse intersections. Sky, foliage and building match Local 50k.
- [Combined broad and central support](../local-nested-support.md#standing-gfx100s-comparisons)
  retains the coarse intersections and keeps the Local 50k sky, building and foliage pixels.
- [Broad fit with a central support check](../local-center-guard.md#standing-gfx100s-comparisons)
  keeps the coarse crossings and the Local 50k sky, building and foliage pixels.
- [Exterior phase transfer and ring-guided correction](../local-exterior-phase-transfer.md#standing-gfx100s-comparisons)
  reproduces Local 50k on sky, building and foliage. The ring changes
  the coarse fence by 15.31 DN16 camera-RGB RMS, with connected crossings.
- [Mixed-optics endpoint](../local-optical-mixture-1024.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings connected. The mixed arm
  changes sky by 1.73 DN16 camera-RGB RMS and the coarse fence by 7.41
  versus sharp regional. Thin building cables and leaf details remain soft.
- [Completed regional weak-wire training](../local-regional-wire-1024.md#standing-gfx100s-comparisons)
  keeps the overcast sky smooth and coarse crossings connected. The
  regional arm changes the sky by 3.90 DN16 RGB RMS and the fence by
  19.03 versus Local 50k. Fine building and foliage detail stay soft.
- [Regional weak-wire training at 512 updates](../local-regional-wire-512.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings connected. The regional
  arm changes the sky by 2.70 DN16 RGB RMS and the chain-link
  fence by 12.57 versus Local 50k. Fine building and foliage detail stay soft.
- [Regional weak-wire training at 128 updates](../local-regional-wire-128.md#standing-gfx100s-comparisons)
  keeps the sky smooth and the coarse chain-link crossings coherent in
  both arms. The regional crop changes by 0.55 DN16 RGB RMS in the sky
  and 2.44 DN16 on the fence versus Local 50k. Fine cables and leaves
  remain soft.
- [Exterior wire verification](../wire-exterior-verification.md#standing-gfx100s-comparisons)
  reproduces the parent sky and foliage with empty proposal banks. The
  coarse fence keeps coherent crossings. The tested building aperture
  has subtle added horizontal contrast and the fine cables stay soft.
- [Held-out frequency refinement](../wire-frequency-refinement.md#standing-gfx100s-comparisons)
  preserves the sky and foliage with empty banks. The innovation fit
  reduces the existing building correction from 3.98 to 2.01 DN16 RGB
  RMS. Coarse fence crossings stay coherent and fine cables stay soft.
- [Directional support windows](../wire-segment-support.md#standing-gfx100s-comparisons)
  reduce the building aperture's previous hard-gate correction from
  3.98 to 1.61 DN16 RGB RMS. The sky stays smooth and the coarse fence
  keeps its crossings.
- [Regional wire contrast](../wire-regional-amplitude.md#standing-gfx100s-comparisons)
  reduces the building correction from 1.61 to 0.74 DN16 camera-RGB
  RMS. The sky and foliage reproduce the parent. The coarse fence
  retains its crossings, with slightly less contrast in the aperture.
- [Whole-photo patch covariance](../scene-patch-covariance.md#standing-gfx100s-comparisons)
  changes the sky by 0.190 DN16 RGB RMS with two-green confirmation.
  The diagonal control has zero sky correction. The coarse fence
  retains its crossings, with soft building wires and leaf details.
- [Covariance checked on separate donors](../scene-patch-crossfit.md#standing-gfx100s-comparisons)
  changes the sky by 0.027 DN16 RGB RMS at the natural matched-flat
  strength. The sky stays smooth and the existing coarse crossings
  stay coherent. Thin wires, bracing and leaf subdivisions stay soft.
- [Wider Bayer windows](../scene-patch-width.md#standing-gfx100s-comparisons)
  change sky by 0.009 DN16 RGB RMS and coarse fence by 1.477.
  Sky stays smooth and the coarse crossing pattern stays coherent.
  Fine building and foliage details remain soft.
- [Dense nearby Bayer donors](../scene-dense-atlas.md#standing-gfx100s-comparisons)
  change sky by 0.016 DN16 RGB RMS and coarse fence by 2.108.
  Coarse crossings stay connected, with soft building and leaves.
- [Phase-paired donor power](../scene-phase-power.md#standing-gfx100s-comparisons)
  changes sky by 0.012 DN16 RGB RMS and coarse fence by 1.798.
  The sky stays smooth and existing fence crossings stay connected.
- [Query phase consensus](../scene-query-consensus.md#standing-gfx100s-comparisons)
  changes sky by 0.012 DN16 RGB RMS and coarse fence by 1.781.
  The coarse links stay connected and fine building and leaf detail stay soft.
- [Shifted Fourier grids](../scene-staggered-phase.md#standing-gfx100s-comparisons)
  change sky by 0.006 DN16 RGB RMS and coarse fence by 1.238 with
  four-grid averaging. The sky stays smooth, the coarse crossings stay
  connected, and fine building and leaf detail stay soft.
- [Joint Fourier support](../scene-coherent-fourier.md#standing-gfx100s-comparisons)
  changes sky by 0.012 DN16 RGB RMS and coarse fence by 2.404 with
  joint gating. Sky stays smooth and coarse links remain connected.
  Thin cables and leaf subdivisions remain soft.
- [Neighboring RAW phase](../scene-phase-neighbors.md#standing-gfx100s-comparisons)
  changes sky by 0.010 DN16 RGB RMS and coarse fence by 2.312 with
  the across-wire check. The sky stays smooth, coarse crossings
  stay connected, and fine cables and leaf subdivisions remain soft.
- [Pooled center and neighboring phase](../scene-pooled-phase.md#standing-gfx100s-comparisons)
  changes sky by 0.009 DN16 RGB RMS and coarse fence by 2.194 with
  the threshold supplement. The sky stays smooth, coarse links
  stay connected and fine foliage stays soft.
- [Separate phase and support](../local-wire-gate-support.md#standing-gfx100s-comparisons)
  keeps the main sky smooth and coarse crossings coherent. The support-only
  lift is largest in foliage, where small leaf subdivisions remain soft.
- [Factored luminance correction](../local-factored-wire.md#standing-gfx100s-comparisons)
  keeps the overcast sky smooth and coarse crossings coherent. The minimum-gain
  head delivers 0.92 DN16 luminance RMS in the sky and 2.37 in the fence.
  Thin cables, bracing and leaf subdivisions stay soft.
- [Continuing-wire supervision](../local-continuing-wire.md#standing-gfx100s-comparisons)
  keeps the overcast sky smooth and the coarse crossings coherent. Thin
  building features and leaf subdivisions remain soft.
- [Signed wire supervision](../local-wire-response.md#standing-gfx100s-comparisons)
  preserves the smooth sky and coherent coarse crossings. The full-band control
  softens small leaves and fine transitions. Building bracing and cables remain soft.
- [Repeat and gap losses](../local-redraw-stability.md#standing-gfx100s-comparisons)
  leave the overcast sky smooth and the coarse crossings coherent. Fine
  bracing, cables and leaf edges remain soft across the three continuations.
- [Mean and individual redraw losses](../local-redraw-average.md#standing-gfx100s-comparisons)
  keep the sky smooth and coarse crossings coherent. Main 160-pixel
  crop changes span 2.54–16.29 DN16 RGB RMS for mean loss versus Local 50k.
- [Aligned-context difference](../aligned-context-delta.md#standing-gfx100s-comparisons)
  changes the sky by 0.30 DN16 RMS versus Local 50k. Existing coarse
  crossings stay coherent, with soft cables and foliage.
- [Local 50k guarded precision](../local50000-guarded-precision.md#native-crops)
  compares three full-frame precision policies. The guard holds all
  near-saturation RGB16 differences within one DN16 of IEEE FP32.
- [Matched local and spatial 50k EMA](../scene-50000-native.md#standing-gfx100s-comparisons)
  retain a smooth sky and clear coarse fence crossings. The sky changes
  by 0.832 DN16 camera RGB RMS between arms.
- [Paired fine-detail continuation](../local-paired-continuation.md#standing-gfx100s-comparisons)
  keeps a smooth sky and coherent coarse fence intersections. Building
  wires and foliage remain soft.
- [Local-only 50k EMA](../local-50000-scoped.md#standing-gfx100s-comparisons)
  changes the four main crops by 0.050–0.182 DN16 RGB RMS versus
  47.5k. Sky stays smooth and coarse crossings remain coherent.
- [Registered Corpus/local band blend](../local-band-mixture.md#standing-gfx100s-comparisons)
  changes the four main crops by 0.792–2.568 DN16 RGB RMS versus
  local 47.5k. The sky is smooth and fine building wires stay soft.
- [Local and spatial 47.5k with frozen blends](../green-covariance-refit.md#standing-gfx100s-comparisons)
  keep a smooth sky and coherent coarse crossings. Updating the blend's
  spatial checkpoint changes the four crops by 0.310–1.103 DN16 RGB RMS.
- [Bayer-gated regional damping](../scene-mixture-wire-gaps.md#standing-gfx100s-comparisons)
  reproduces the band-limited sky crop. Foliage and coarse fence change
  by 2.300 and 2.789 DN16 camera-RGB RMS. Coarse crossings stay coherent.
- [Corpus 100k with compiled DINO](../corpus100k-trt-dino.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings coherent. The four native
  crops differ from IEEE FP32 by 0.186–0.301 DN16 RGB RMS.
- [Corpus 100k FP16 batch replay](../corpus100k-fp16-batch.md#standing-gfx100s-comparisons)
  keeps all tile origins fixed. The sky remains smooth and coarse
  crossings stay connected. Building wires and leaf subdivisions stay soft.
- [Corpus 100k overlap sweep](../corpus100k-overlap.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings coherent. Overlap 32 changes
  the four native crops by 4.16–9.89 DN16 RGB RMS versus compiled 64,
  with larger changes around lights elsewhere in the full frame.
- [Corpus 100k TensorRT kernel selection](../corpus100k-trt-tactics.md#standing-gfx100s-comparisons)
  keeps a smooth sky and coherent coarse crossings. The four native crops
  change by 0.201–0.305 DN16 RGB RMS versus eager FP16.
- [Corpus 100k FP16 cuDNN tuning](../corpus100k-cudnn-fp16.md#standing-gfx100s-comparisons)
  keeps a smooth sky and coherent coarse crossings. All four native crops
  differ by at most 0.110 DN16 RGB RMS from ordinary FP16.
- [Corpus 100k FP16 tile transport](../corpus100k-device-tiles.md#standing-gfx100s-comparisons)
  reproduces the ordinary FP16 values in all four viewed crops. The sky is
  smooth, coarse crossings are coherent and fine wires and leaves are soft.
- [Band-limited regional refit](../scene-mixture-upper-band.md#standing-gfx100s-comparisons)
  changes the sky by 1.41 DN16 camera-RGB RMS and the coarse fence by 6.57
  versus Corpus 100k. Sky stays smooth and coarse crossings stay coherent.
- [Regional endpoint mixture](../scene-gated-mixture.md#standing-gfx100s-comparisons)
  keeps the sky smooth and coarse crossings coherent. The sky and fence
  change by 0.78 and 3.46 DN16 camera-RGB RMS versus Corpus 100k.
- [Full-sampling opposite-view checks](../full-sampling-detail-check.md#standing-gfx100s-comparisons)
  keep a smooth sky and coherent coarse crossings in the confined-band mix.
  The unconfined boost visibly adds outlines around leaves and coarse mesh.
- [Complementary Bayer checks](../split-bayer-neural.md#standing-gfx100s-comparisons)
  keep the full-input sky smooth and coarse crossings coherent. Quincunx
  half-input guides add visible sky mottle and coarse-fence moiré.
- [Exterior texture covariance](../scene-raw-covariance.md#standing-gfx100s-comparisons)
  changes the sky by 0.024 DN16 RGB RMS in the whole-pattern arm. The
  unscaled coefficient lift changes some fence and foliage contrast.
  Coarse crossings are already coherent.
- [Single-direction Bayer fallback](../bayer-single-direction.md#standing-gfx100s-comparisons)
  changes foliage by 0.927 DN16 RMS before its spatial check. The checked
  version matches all four prior crops.
- [Missing-signal Bayer phase](../bayer-phase-residual.md#standing-gfx100s-comparisons)
  changes the coarse fence by 0.620 DN16 RMS versus the prior rotation.
  Both coarse directions remain coherent and the other three crops match.
- [Local Bayer phase rotation](../bayer-local-phase-transfer.md#standing-gfx100s-comparisons)
  changes the coarse fence by 0.209 DN16 RMS with no new crossings. The
  other three main crops reproduce the phase-veto output.
- [Local Bayer deficit checks](../bayer-local-deficit.md#standing-gfx100s-comparisons)
  reproduce sky, building and foliage and change the coarse fence by
  0.191 DN16 RMS with the phase veto. Coarse crossings remain coherent.
- [Closer disjoint Bayer donors](../bayer-near-donors.md#standing-gfx100s-comparisons)
  change the coarse fence by at most one display code. Sky stays
  smooth and the fine building cables and foliage stay soft.
- [Cross-green carrier agreement](../bayer-cross-evidence.md#standing-gfx100s-comparisons)
  finds no eligible exterior proposal in the four main crops. The
  viewed prior fit keeps a smooth sky and coherent coarse crossings.
- [Corpus 100k FP16 tile settings](../corpus100k-fp16-throughput.md#standing-gfx100s-comparisons)
  retain the smooth sky and the visible coarse crossings. Larger tiles
  change some clipped light fringes elsewhere in the full-frame output.
- [Corpus 100k TensorRT inference](../corpus100k-faster-inference.md#standing-gfx100s-comparisons)
  preserves the visually smooth sky and coarse chain-link crossings in
  the FP16 engine. Fine foliage and building wires stay soft.
- [Disjoint exterior Bayer phase](../bayer-phase-quadrature.md#standing-gfx100s-comparisons)
  keeps a smooth sky and both coarse fence directions. Thin building cables
  and leaf details remain soft.
- [Distant Bayer phase gating](../bayer-distant-phase-gate.md#standing-gfx100s-comparisons)
  retains smooth sky and both coarse fence directions. Fine building wires
  and foliage remain soft across the near, distant and fixed phase variants.
- [64-pixel Bayer carrier fitting](../bayer-carrier-scale.md#standing-gfx100s-comparisons)
  retains both directions of the coarse fence. Sky, building and foliage
  crops reproduce the distant gate pixel for pixel.
- [Shared Bayer phase geometry](../bayer-shared-phase.md#standing-gfx100s-comparisons)
  finds support for small spacing shifts in the coarse fence. Its
  intersections stay coherent. Sky, building and foliage match the fixed fit.
- [Exterior Bayer bend estimation](../bayer-exterior-bend.md#standing-gfx100s-comparisons)
  slightly changes coarse wire contrast. The other three main crops
  reproduce the fixed fit at display precision.
- [Bend-aligned donor spectra](../bayer-warped-spacing.md#standing-gfx100s-comparisons)
  reproduce all four preceding joint-checked crops. The sky stays
  smooth and coarse crossings remain coherent.
- [Local amplitude envelopes](../bayer-amplitude-envelope.md#standing-gfx100s-comparisons)
  preserve the visible coarse weave. Checked green and all-color fits
  reproduce the sky, building and foliage at display precision.
- [Adaptive Bayer blending](../bayer-phase-shrinkage.md#standing-gfx100s-comparisons)
  keeps the sky visually smooth and the coarse fence coherent. Building
  wires and fine leaves stay soft.
- [Wider Bayer neighborhoods](../wide-bayer-neighborhood.md#standing-gfx100s-comparisons)
  keep the sky smooth and coarse fence crossings coherent. Fine building
  wires and foliage remain soft.
- [Competing-wave validation](../competing-wave-validation.md#standing-gfx100s-comparisons)
  retains a smooth sky and coherent coarse crossings. Fine building
  lines and foliage stay soft.
- [Directional gap supervision](../directional-gap-training.md#standing-gfx100s-comparisons)
  leaves a smooth sky and coherent coarse crossings. Fine foliage and
  building wires remain soft.
- [Matched local and spatial 25k models](../scene-full-epoch-25k.md#standing-gfx100s-comparisons)
  show little visible change from 20k in the smooth sky, coarse fence,
  foliage and building details.
- [Matched local and spatial 30k models](../scene-full-epoch-30k.md#standing-gfx100s-comparisons)
  retain the smooth sky and coherent coarse crossings. Fine leaf tips and
  building cables stay soft.
- [Matched local and spatial 40k models](../scene-full-epoch-40k.md#standing-gfx100s-comparisons)
  keep a smooth sky and coherent coarse crossings. Fine cables and leaves
  stay soft. Spatial 40k changes the coarse fence by 3.571 DN16 RMS versus 35k.
- [Matched local and spatial 35k models](../scene-full-epoch-35k.md#standing-gfx100s-comparisons)
  retain the smooth sky and coherent coarse crossings. Fine leaf
  and building details stay soft.
- [Within-window phase localization](../local-phase-envelope.md#standing-gfx100s-comparisons)
  keeps the smooth sky and coherent coarse wires. The fine building and
  foliage details remain soft.
- [Learned phase gate mixtures](../phase-correction-mixture.md#standing-gfx100s-comparisons)
  retain a smooth sky and coherent coarse crossings. Fine foliage and
  building wires remain soft.
- [Reserved Bayer waveform checks with a local edge](../phase-edge-validation.md#standing-gfx100s-comparisons)
  retain coherent coarse crossings and a visually smooth sky. Fine
  building wires and foliage stay soft.
- [Local RAW activity gates](../phase-activity.md#standing-gfx100s-comparisons)
  keep the sky smooth and reinforce some existing coarse-fence crossings.
  Fine building lines and foliage remain soft.
- [Bayer phase on local 20k](../quiet-parent-phase.md#standing-gfx100s-comparisons)
  keeps the sky smooth and slightly reinforces existing coarse fence texture.
  The fine building wires and foliage stay soft.
- [Matched local and spatial 20k models](../scene-full-epoch-20k.md#standing-gfx100s-comparisons)
  keep the sky smooth and both coarse fence directions coherent. Fine
  building lines and leaves remain soft.
- [Indexed Bayer phase and neighbor pairs](../compact-spectral-witness.md#standing-gfx100s-comparisons)
  preserve the smooth overcast sky and coherent coarse fence. The additional
  checks leave the fine building lines and foliage soft.
- [Refined weak-wire phase](../subbin-spectral-witness.md#standing-gfx100s-comparisons)
  preserves the smooth sky and coarse fence crossings. Fine building
  wires and foliage stay soft.
- [Exact gap supervision and Bayer witnesses](../learned-spectral-gaps.md#standing-gfx100s-comparisons)
  retain a smooth sky and coherent coarse crossings across both sets of
  native comparisons. Fine building lines and foliage remain soft.
- [Learned spectral corrections](../learned-spectral-detail.md#standing-gfx100s-comparisons)
  match the visually smooth Corpus 100k sky and preserve coarse crossings.
  Fine building detail and foliage stay soft.
- [Surrounding RAW spectral priors](../scene-spectrum-detail.md#standing-gfx100s-comparisons)
  keep the sky visually smooth. The unbounded RAW-mean lift adds foliage
  and building grain. Matching the retained phase reduces the added grain.
- [Local and spatial scene context at 15k](../scene-full-epoch.md#standing-gfx100s-at-update-15000)
  both keep a smooth sky and visible coarse crossings. Fine building lines
  and foliage remain soft.
- [Corpus 100k FP32 and FP16](../corpus100k-mixed-precision.md#standing-gfx100s-comparisons)
  compare the actual full-frame outputs on the sky, building, foliage and coarse
  fence. Both precisions keep the sky smooth and preserve the visible crossings.
- [Exterior-frequency wire colour](../query-exterior-colour.md#standing-gfx100s-comparisons)
  reproduces the prior four main comparisons, including the smooth sky and
  coherent coarse fence crossings.
- [Reserved Bayer wire colour](../query-signed-colour.md#standing-gfx100s-comparisons)
  preserves the preceding sky, coarse fence, building and foliage pixels.
- [Dense regional scene context](../scene-regional-context.md#standing-gfx100s-comparisons)
  retains smooth sky and both coarse wire directions. Raising the full
  preview to 3,072 changes the coarse fence more than the hybrid does.
- [Neighboring Bayer gap localization](../query-gap-shoulders.md#standing-gfx100s-comparisons)
  reproduces the previous comparison in all four main crops, including
  the smooth sky and both coarse fence directions.
- [Shared Bayer gap check](../query-shared-gap.md#standing-gfx100s-comparisons)
  reproduces the preceding sky, fence, foliage and building pixel for pixel.
  The sky stays smooth and the coarse fence retains both directions.
- [Per-direction wire shape](../query-shape-routing.md#standing-gfx100s-comparisons)
  checks both routing policies. The main sky stays smooth and all four main
  crops reproduce the earlier exterior result.
- [Checked donor wire shape](../query-donor-bandlimit.md#standing-gfx100s-comparisons)
  reproduces the sky, building, foliage and coarse fence from the
  exterior-donor comparison. The test only changes the left cab.
- [Exterior donor fallback with checked bands](../query-donor-composition.md#standing-gfx100s-comparisons)
  preserves all four main crops from the checked-band review. The sky
  is smooth, the coarse diamonds remain visible and fine wires stay soft.
- [Checked Bayer harmonics](../query-checked-junctions.md#standing-gfx100s-comparisons)
  leave the sky, building and foliage pixel-identical to the preceding wide
  fit. Both coarse fence directions remain visible, with a small change at crossings.
- [Three-quarter weak amplitude](../query-local-gap.md#standing-gfx100s-comparisons)
  reproduces the previous exterior-checked crops. Sky remains smooth
  and both coarse fence directions stay visible.
- [Exterior bent-phase witness](../query-exterior-witness.md#standing-gfx100s-comparisons)
  rejects faint building modulation from the unguarded pooled proposal
  and returns all main crops to the wide fit. The sky stays smooth.
- [Scene-contour Bayer aggregation](../query-contour-support.md#standing-gfx100s-comparisons)
  leaves the sky, building and foliage at Corpus 100k. The coarse fence
  retains both crossing directions and looks like the wide fit.
- [Local weak-carrier support](../query-phase-support.md#standing-gfx100s-comparisons)
  keeps the sky, foliage and building at Corpus 100k. Both coarse fence
  directions remain visible and the deficit check changes them very little.
- [Checked Bayer curvature](../query-phase-curvature.md#standing-gfx100s-comparisons)
  keeps the overcast sky, foliage and building at the 100k parent.
  Small frequency shifts preserve both coarse fence directions.
- [Sensor-anchored Bayer fits](../query-frequency-consensus.md#standing-gfx100s-comparisons)
  keep the sky, foliage and building at the 100k parent. The two coarse
  fence directions remain visible.
- [Reserved Bayer query search](../query-bayer-reserve.md#standing-gfx100s-comparisons)
  returns the same sky and foliage as Corpus 100k. It retains both coarse
  fence directions. The thinnest building cables remain soft.
- [Narrow exterior RAW peaks](../donor-peak-prominence.md#standing-gfx100s-comparisons)
  leave the sky pixel-identical and retain both coarse-fence directions.
  Building corrections are smaller and fine cables and foliage stay soft.
- [Local RAW support and exterior phase](../green-gap-validation.md#standing-gfx100s-comparisons)
  preserves the overcast sky pixel for pixel. The coarse fence keeps both
  directions, with little change to fine foliage or thin building cables.
- [Full-epoch scene run at update 12,000](../scene-full-epoch.md#standing-gfx100s-at-update-12000)
  shows a smooth sky and both coarse wire directions in the matched EMAs.
  Fine leaf tips, brackets and cables remain soft.
- [Full-epoch scene run at update 10,000](../scene-full-epoch.md#standing-gfx100s-at-update-10000)
  shows a smooth sky and both coarse fence directions in the matched
  EMAs. Fine leaf margins and building cables remain soft.
- [Full-epoch scene run at update 7,500](../scene-full-epoch.md#standing-gfx100s-at-update-7500)
  shows coarse crossings and a smooth sky in both EMAs. Fine foliage
  and building details remain soft.
- [Full-epoch scene run at update 5,000](../scene-full-epoch.md#standing-gfx100s-at-update-5000)
  compares both matched EMAs. The sky stays smooth, both coarse crossing
  directions survive, and fine leaf edges and building cables stay soft.
- [Full-epoch scene run at update 2,000](../scene-full-epoch.md#standing-gfx100s-at-update-2000)
  compares both matched EMAs. Sky stays smooth, both coarse-fence directions
  survive, and the thinnest building and foliage structures remain soft.
- [Green alias separation and exterior RAW](../quincunx-green.md#standing-gfx100s-comparisons)
  keep the sky smooth and both coarse crossing directions visible.
  Dense reconstruction at original strength changes the coarse fence more
  than the calibrated lift. Fine foliage and small cables remain soft.
- [Surrounding RAW strength](../context-strength.md#standing-gfx100s-comparisons)
  compares aligned and mirrored whole-frame information. Native output
  changes are small and the main sky remains smooth.
  [Native-green innovation](../green-phase-innovation.md#standing-gfx100s-comparisons)
  also retains both coarse crossing directions, with fine foliage and cables soft.
- [Weak-edge teacher and measured-step gate](../weak-edge-distill.md#standing-gfx100s-comparisons)
  cover all four main crops against V120 and Corpus 100k. Sky remains smooth
  and coarse crossings are visible. Thin cables and fine foliage remain soft.
- [Paired native luminance correction](../paired-luminance-detail.md#standing-gfx100s-comparisons)
  compares the frozen Corpus 100k plus each head against Corpus 100k and V120.
  With both support windows the sky stays smooth, the coarse fence keeps its
  crossings, and thin cables and foliage remain soft.
  [Exact orientation averaging](../paired-head-symmetry.md#standing-gfx100s-comparisons)
  gives similar native results across all four main crops.
  [Bayer innovation smoothing](../paired-feedback-paths.md#standing-gfx100s-comparisons)
  keeps the sky and coarse fence intact. Cables and foliage remain soft.
  [Separate quiet smoothing](../paired-flat-companion.md#standing-gfx100s-comparisons)
  also keeps both coarse crossing directions and a smooth sky.
  [Completed projected repeat heads](../paired-shape-stability.md#standing-gfx100s-comparisons)
  keep the sky smooth and coarse fence coherent, with soft thin wires and foliage.
  [Standard repeat endpoint](../paired-repeat-stability.md#standing-gfx100s-comparisons)
  shows similar sky and coarse crossings with both repeat-loss weights.
- [V120/V121 primary and full-frame review](../v120-v121-primary.md): the general
  baseline, including matched full-frame noise conditioning.
- [V131 20k endpoint](../v131-endpoint-quality.md) and
  [V132 20k endpoint](../v132-endpoint-quality.md): sky, building, foliage and
  chain-link fence, plus both fine-cab profiles; weak crossings remain unresolved.
- [Matched2k scene-context arms](../whole-scene-context-native-review.md): local-only,
  pooled and spatial conditioning, all main regions/both cab profiles actually
  viewed. Main detail stays close to V120; no convincing new fine crossings.
  The [completed64-source study](../whole-scene-context-development64.md) adds
  diagnostic/intervention results for these same endpoints; it reuses these
  exact GFX outputs, with no new camera-score claim.
  [Both primary camera panels](../whole-scene-context-camera-review.md) now have
  separate completed numerical/native review for these endpoints; full427 photos
  remain pending.
- [Full guided phase review](../neural-guided-phase-full-panel.md) and
  [joint-color fine support](../joint-fine-colour-support.md): available detail
  experiments with response/tint gains and persistent flat/color costs.
- [Full-corpus control10k midpoint](../full-corpus-control10k-review.md): all four
  main regions and both cab profiles/ROIs/JPEGs actually viewed against matched
  V120. Sky smooth, building/foliage soft, coarse fence similar; no convincing
  new fine crossings. This midpoint does not fill the broad camera panels.
  The [six-model execution/raw-EMA follow-up](../training-execution-quality.md)
  adds all three77-step profiles and10k raw, with26 boards actually viewed.
  No convincing new crossings; broader endpoint scores remain pending.
- [Completed corpus20k](../full-corpus-control20k-review.md): all main regions and
  both cab ROIs/profiles/JPEGs viewed. Sky smooth, foliage/building soft, coarse
  fence similar; no convincing new faithful fine crossings. The separate
  [ADC-bin diagnostic](../adc-bin-consistency.md) bypasses these positive-noise
  inputs identically and adds no new GFX image. The [separate full427 and
  known/unseen panels](../full-corpus-control20k-primary.md) are complete.
- [Disjoint RAW direction-guide stress](../scene-wave-guides.md): the coarse
  fence guide leaves the sky unchanged. Building and foliage changes are
  slight, and the coarse lattice remains visible. The companion cab test
  finds a modulation tradeoff and no clear new crossings.
- [RAW phase profiles](../guided-phase-profiles.md): the guided phase-profile
  crop is exactly unchanged from V120 in sky and building. Foliage remains
  soft. The coarse fence has a slight modulation change.
- [Phase-fit shrinkage](../guided-phase-fit-shrinkage.md) still gives exactly
  zero correction in sky and building. The coarse fence keeps its existing
  crossings and foliage stays soft.
- [Pooled RAW support](../fold-support-pooling.md) reproduces the sky exactly.
  The building changes by 0.42 DN16 RMS, the coarse lattice stays coherent,
  and foliage remains soft.
- [Phase-profile agreement](../phase-profile-agreement.md) reduces the
  building correction to 0.166 DN16 RMS. Sky still matches V120, and coarse
  crossings and foliage look similar to the pooled gate.
- [Donor subharmonics](../donor-subharmonics.md) revises one coarse-fence
  direction. Its visible crossings look similar. Sky, building, and
  foliage reproduce the earlier pooled results.
- [Long-schedule 20k checkpoint](../full-corpus-long20k-native.md) compares
  all four areas with V120 and short 20k. The coarse crossings remain
  visible, and foliage and building details remain soft.
- [Long-schedule 50k checkpoint](../full-corpus-long50k-native.md) retains
  the smooth sky and visible coarse crossings. Small building features
  and foliage remain soft against the independent reference.
- [Long-schedule 86k checkpoint](../full-corpus-long86k-native.md#native-gfx100s-review)
  retains the smooth sky and visible coarse crossings. Small hardware,
  cables and fine leaves remain soft. [All four ADC-bin modes](../full-corpus-long86k-adc.md#standing-gfx-review)
  reproduce those positive-noise outputs exactly.
- [Full-corpus 100k endpoint](../full-corpus-long100k.md#native-gfx100s-review)
  compares V120, 86k and 100k on all four main regions and both cab
  profiles. The overcast sky stays smooth and the coarse lattice remains
  coherent. Fine building hardware and foliage stay soft.
- [Expanded scene local-only 12k](../expanded-scene-local12k.md#native-crops-and-standing-gfx-scenes)
  compares the new EMA with its 100k parent and V120. The smooth sky and
  coherent coarse lattice hold. Fine building hardware and foliage remain soft.
- [Expanded scene spatial 12k](../expanded-scene-spatial12k.md#matched-development-and-standing-gfx-review)
  compares both matched 12k arms with 100k and V120. The sky stays smooth and
  the coarse fence keeps its crossings. Fine hardware and leaves remain soft.
- [Localized spatial 2,400](../scene-local-contrast-2400.md#first-endpoint-standing-gfx-review)
  compares the first localized EMA with V120, Corpus 100k and spatial 12k.
  The sky stays visibly smooth and both coarse fence directions survive.
  Thin cables and fine leaves remain soft.
  The [plain local control](../scene-local-contrast-2400.md#plain-local-control)
  has the same visible limitations on all four standing crops.
  The [plain spatial control](../scene-local-contrast-2400.md#plain-spatial-standing-gfx-review)
  keeps a smooth sky and visible coarse crossings, with soft leaf tips
  and smaller bracket cables.
  The [four-arm comparison](../scene-local-contrast-2400.md#matched-standing-gfx-review)
  includes localized local, which keeps the existing coarse crossings
  and smooth sky. Fine foliage and bracket details remain soft.
- [Disjoint RAW patch search](../natural-raw-donor-evidence.md#standing-gfx100s-scenes)
  keeps the Corpus 100k crop bytes in all four main contexts.
  The foliage coarse match fails the local fine-detail check.
- [Local wire transmission](../mesh-background-transmission.md#standing-gfx100s-checks)
  keeps the existing coarse crossings with a modest contrast change.
  Sky, foliage and building reproduce the respective parent pixels.
- [Preview resolution comparison](../scene-preview-scale.md#standing-gfx100s-checks)
  preserves the smooth sky and the two coarse fence directions at 1,024,
  2,048 and 3,072 pixels. Thin cables and fine leaves stay soft.
- [Matched near-ADC continuation](../near-adc-bridge-training.md#standing-gfx-scenes)
  compares both 800-update endpoints against 100k and V120. The sky
  stays smooth and the coarse lattice and dark foliage look close to 100k.
  The fixed measurement corrections return the same predictions.
- [Isolated RAW line fit](../isolated-raw-line.md#native-detail-and-standing-cameras)
  finds no eligible isolated ridge in any of the four main contexts.
  Both fits return the local-only 2k parent exactly. All four views
  retain the smooth sky, coherent coarse fence, and soft fine detail.
- [Multiple RAW line guides](../multiple-raw-line-guides.md#standing-gfx100s-scenes)
  compares two surround searches on the same local-only 2k parent.
  The shoulder check returns the sky, foliage and fence crops exactly.
  It makes a small change to the building crop. The existing coarse
  crossings stay coherent and the fine hardware stays soft.
- [Pooled local line evidence](../weak-line-pooled-evidence.md#standing-gfx100s-checks)
  compares continuous, gap and edge fits on the same local-only 2k parent.
  Sky, foliage and coarse fence match that parent exactly. Small building
  corrections leave the fine hardware soft.
- [Joint mesh phase](../joint-mesh-phase.md#standing-gfx100s-checks)
  tests a broader bank of two-direction exterior phase proposals.
  All four replays return their local-only 2k parent. The sky stays
  smooth and the existing coarse crossings remain visible.
- [Localized donor mesh](../local-donor-mesh.md#standing-gfx100s-checks)
  admits both measured directions on the coarse fence. The extra query
  check rejects the building correction and returns the sky and foliage
  to the local-only 2k parent.
- [Crop-placement mesh review](../local-mesh-stability.md#standing-gfx100s-crops)
  keeps the coarse fence correction across 13 overlapping queries. The
  combined fit returns sky, building and foliage to the local-only 2k parent.
- [Wider donor geometry](../local-mesh-projective.md#standing-gfx100s-review)
  finds 21 additional coarse-fence tiles supporting the same pair. The
  wider fit accepts perspective and keeps coherent crossings. Sky,
  building and foliage retain the local-only 2k parent.
- [Audited mesh gap support](../local-mesh-gap-support.md#standing-gfx100s-review)
  returns every main native crop to its exact wider-donor output with
  crossed checks. The local-deficit ablation slightly reduces part of
  the coarse-fence correction. Sky, building and foliage keep the parent.
- [Distributed Bayer gap audit](../local-mesh-distributed-audit.md#standing-gfx100s-review)
  reproduces the column audit on all four main native crops. Both views
  keep the coarse crossings, smooth sky, and the same soft thin braces.
- [Adjacent donors and exterior phase](../donor-phase-transport.md#standing-gfx100s-review)
  keep the earlier main-scene crops and show new crossings in the
  separate right fine cab crop. The sky stays smooth and the main
  fence crossings remain visible.
- [Smooth RAW support](../smooth-mesh-support.md#standing-gfx100s-review)
  slightly reduces coarse fence contrast. Sky, foliage and building
  retain the same pixels in the smooth and step variants.
- [Side-dependent step fit](../mesh-step-continuity.md#standing-gfx100s-review)
  keeps the coarse crossings with mild contrast changes. Sky, foliage
  and building retain their pixels. The direct rear rescale was also viewed.
- The refined foreground-edge check reproduces the packaged adjacent-donor
  pixels in all four main crops, preserving the smooth sky and coarse fence.
  [Refined edge playback](../mesh-refined-edge.md#standing-gfx100s-review).
- The finite footprint attenuates the coarse fence by 2.18 DN16 RMS.
  Crossings remain visible, and the sky, building and foliage reproduce
  the adjacent-donor outputs. [Finite-support playback](../mesh-shrunk-footprint.md#standing-gfx100s-review).
- The pooled and elliptical audits retain the smooth sky, soft
  building rails and foliage. The half-site ellipse check makes
  a small contrast cut on the coarse fence and keeps its crossings.
  [Native pooled comparisons](../mesh-pooled-gap-evidence.md#standing-gfx100s-review).
- Averaging RAW gap proposals and refitting their strength keep the
  sky smooth and the coarse fence crossings visible. The refit gives
  a larger coarse contrast cut. [Native mean and refit comparisons](../mesh-averaged-gap.md#standing-gfx100s-review).
- Tapering gives a small reduction in the coarse-fence contrast
  cut relative to the uniform strength refit. The coarse crossings
  stay visible and the sky remains smooth.
  [Tapered refit review](../mesh-tapered-strength.md#independent-noise-and-standing-photos).
- Off-grid footprint refinement leaves sky, building and foliage
  pixels identical to the adjacent-donor path. Coarse crossings
  remain visible after a small local contrast cut.
  [Refined footprint review](../mesh-refined-footprint.md#standing-gfx100s-review).
- A curved foreground and affine rear contrast preserve the
  adjacent-donor coarse crossings. The sky, foliage and building
  retain their previous pixels. [Native nuisance comparison](../mesh-gap-information.md#standing-gfx100s-review).
- Both donor-tint variants match the local audit exactly. The
  sky retains its smooth pixels and the coarse crossings stay visible.
  [Native tint comparison](../mesh-donor-tint.md#standing-gfx100s-review).
- [Near-ADC residual comparison](../noisy-cfa-residual.md#both-standing-gfx100s-comparisons)
  compares two experimental positive-noise corrections above 86k. The
  sky stays smooth and the coarse fence keeps the same crossings. The
  opt-in bounded correction returns these higher-noise predictions exactly.
  The [coarse color correction](../coarse-adc-color.md) also returns them exactly.
- [Oriented RAW support](../oriented-raw-support.md) gives the same sky
  pixels. The rectangles make small changes to the building, foliage,
  and coarse fence, with the main crossings still visible.
- [Joint Bayer phase-profile evidence](../joint-phase-profile-support.md)
  gives the same sky pixels as V120. The building and foliage stay
  soft and the coarse fence retains its visible crossings.
- [Donor waveform fitting](../donor-phase-support.md) reproduces the
  V120 sky. The coarse crossings remain visible with subtle
  modulation changes. The foliage and thin building detail stay soft.
- [Post-validation RAW refits](../phase-refit-delivery.md) reproduce the
  V120 sky in linear RGB and show a subtle change in coarse-fence
  contrast. Foliage and thin building detail stay soft.
- [Bounded guide recentering](../phase-guide-recenter.md) preserves the
  V120 sky pixels and changes modulation around the coarse crossings.
  Foliage and thin building hardware stay soft.
- [Edge exclusions for guide selection](../phase-guide-edge-guard.md)
  activate on the building crop. Sky, foliage and coarse fence keep
  the previous fit.
- [Shared RAW waveform](../shared-phase-shape.md) matches the V120 sky,
  preserves visible coarse-fence crossings and leaves foliage and fine
  building hardware soft.
- [Disjoint-donor waveform](../donor-waveform.md) matches the V120 sky
  and the independent building fit. Foliage remains soft and coarse
  crossings remain visible.
- [Same-side validation](../phase-edge-side.md) activates only on the
  building. Sky matches V120, and foliage and coarse fence reproduce
  the original guarded fit.
- [Bright-side cross-edge validation](../asymmetric-phase-evidence.md)
  matches V120 on sky and building. Foliage and the coarse fence
  reproduce the same-side validation fit.
- [RAW guide cross-check](../phase-guide-crosscheck.md) matches V120 on sky,
  makes small changes to the building and foliage, and alters local coarse-fence
  modulation. The visible crossings persist.
- [RAW phase drift](../phase-drift.md) reproduces the cross-checked sky and
  coarse fence in linear RGB. The small foliage and building shifts
  leave thin details soft.
- [Measured donor geometry](../donor-phase-geometry.md) uses the planar
  fallback in all four areas. The sky stays smooth and visible coarse
  crossings remain. The [50k ADC projection](../full-corpus-long50k-native.md#calibrated-adc-follow-up)
  also verifies exact bypass on these positive-noise inputs.
- [Opposing donor checks](../bracket-phase-geometry.md) reproduce all
  four guarded crops in both orientations. The donor neighborhood
  view shows an interruption in the coarse lattice above the query.
- [Searching surrounding RAW](../search-donor-geometry.md) keeps the sky
  identical, retains the coarse crossings and makes small building and
  foliage changes. The coarse fence returns close to V120.
- [Whole-frame donor ranking](../screened-scene-donors.md) reproduces its
  matched spectral search on all four main crops. The near-context
  control changes the coarse fence slightly while retaining its crossings.
- [Appearance-first ranking](../affinity-first-donors.md) keeps the sky and
  coarse fence identical to V120. Building and foliage detail remain
  soft. The second-direction follow-up reproduces all four outputs.
- [Localized donor validation](../localized-donor-validation.md#native-gfx100s-comparisons)
  returns the sky, building and coarse fence to exact V120. Foliage
  changes by 1.223 DN16 RMS and fine leaves stay soft.
- [Full-frame window ranking](../scene-window-donors.md#native-gfx100s-review)
  keeps the sky, building and foliage at V120 and avoids the wider
  spectral search's purple/green building bands. The coarse fence
  changes by 8.93 DN16 RMS, with the visible crossings retained.
- [Two-boundary query fit](../query-rail-background.md#native-gfx100s-review)
  weakens the purple/green building bands even with the spectral
  guide fixed, reducing correction RMS from 31.55 to 3.92 DN16.
  The full-frame guide arm keeps the sky, building and foliage at
  V120 and retains the visible coarse crossings.
- [Surface-constrained phase averaging](../surface-phase-aggregation.md#native-gfx100s-review)
  keeps the same sky, building and foliage outputs with full-frame
  guides. The energy cap reduces added color in the spectral building
  arm and retains the visible coarse-fence crossings.
- [Local phase bounds](../local-phase-bounds.md#native-gfx100s-review)
  keep sky, building and foliage at V120 with full-frame guides.
  Both retain the visible coarse crossings. The local-energy
  correction is smaller than the signed peak correction.
- [Flexible query boundaries](../flexible-query-edges.md#native-gfx100s-review)
  keep sky, building and foliage at V120 with full-frame guides
  and retain the coarse crossings. With the fixed spectral
  guide, four boundaries reduce the building correction to 2.94 DN16.
- [Nested background screening](../screened-query-edges.md#native-gfx100s-review)
  reproduces the unscreened curves on all fixed crops at the
  nominal gate. The sky stays smooth and the coarse crossings persist.
- [Cross-color validation](../cross-colour-refit.md#native-gfx100s-review)
  keeps sky at V120 and increases the full-frame coarse-fence correction
  with joint evidence. The visible lattice persists without new crossings.
  Spectral foliage corrections increase without clear recovery of fine leaves.
- The [uniform fundamental fit](../wire-envelopes.md#native-gfx100s-review)
  keeps the sky and coarse crossings. The spectral building correction
  falls from 2.94 to 1.46 DN16 RMS relative to V120. Foliage stays soft.
- [Reserved RAW footprints](../reserved-wire-footprint.md#native-gfx100s-review)
  keep the sky at V120. The low-margin spectral arm adds a faint building
  modulation. The partner-only arm retains the uniform coarse fence and
  adds no new crossings.
- [Eight-knot footprint transfer](../scene-wire-footprint.md#native-gfx100s-review)
  keeps the sky and coarse fence. The spectral foliage correction grows
  slightly, with no clear new leaf detail.
- The [wider donor bank](../donor-frequency-bank.md#native-gfx100s-review)
  keeps the sky and coarse crossings. Both reserve rules reproduce
  the original guide fit. Donor-only selection reduces the spectral
  building correction from 2.94 to 1.74 DN16 RMS relative to V120.
- [Shared perspective](../shared-projective-phase.md#native-gfx100s-review)
  leaves the sky at V120. Applying the same estimated plane to both
  directions strengthens the coarse-fence correction and adds slight
  mottling, with no clear new crossings. Companion-only transfer keeps
  the coarse-fence result from the planar fit.
- [Narrow wire profiles](../finite-wire-profiles.md#native-gfx100s-review)
  keep the sky at V120 and retain the coarse-fence correction when
  focusing on the companion. Replacing the dominant direction with a
  narrow profile softens the coarse modulation. Fine leaves remain soft.
- [Localized frequency search](../localized-guide-frequency.md#native-gfx100s-review)
  keeps the sky and visible coarse crossings. The uniform spectral
  fallback strengthens the building correction without clear new detail.
- [Faint ADC follow-up](../full427-faint-adc.md) verified that both models return
  their original positive-noise output for this scene.
- [A-only innovation validation](../parent-innovation-validation.md) matches
  V120 on sky and weakens the prior analytic fit's building fringe. Foliage
  stays soft and the coarse lattice remains visible.
- [Spatial preview intervention](../scene-context-extent.md) changes foliage
  and coarse-fence output when blurring context outside an unchanged RAW tile.
  Sky stays smooth and the existing coarse crossings persist.
- [Trained scene spectral gain](../scene-spectral-detail.md) changes the
  fixed sky and coarse fence by less than 0.76 DN16 RMS. The sky stays smooth,
  and fine building and foliage detail remain soft.
- [Spectral gain follow-up](../scene-spectral-gain-headroom.md) retains visible
  coarse fence diamonds and a smooth sky. Fine leaves and building metal
  detail remain soft after retuning.
- [Fine green mesh](../gfx-green-mesh.md): the separate DSCF3842/3835 test.

The standing main scene is **DSCF3879 ISO6400 / DSCF3880 ISO100**. The low-ISO
capture differs in aperture and moving subjects and is a qualitative reference,
not exact GT. Older sections retain their original captures and status wording;
they are not a live experiment queue. [Current choices](../current-model.md).

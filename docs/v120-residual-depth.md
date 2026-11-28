# V120 residual blocks on ordinary and clipped tiles

Keep the full DRUNet for general restoration. Removing one encoder block
improved two-stop exposure recovery by **0.351 dB** on the fixed 427 photos
when restricted to tiles meeting the existing clipped-context rule. On 96
separate photos with varied camera color responses, the same rule **lost
0.308 dB**. Omitting only DINO on qualifying tiles gained 0.155 dB and
0.115 dB on the two panels. [Existing clipped-context option](clipped-context.md)

## Selecting blocks on development photos

V120 Small has 28 DRUNet residual blocks. Each adds two learned convolutions
to an identity path. We kept the EMA weights
`a9d9b6b4f974e24a6b11e5e740aab32314233a7f53c056cf37c7d2aac1c589fb`,
DINO and physical camera transforms and replaced one block at a time with
the identity. We compared the 28 candidates to the full model on 24
validation photos with simulated 16-bit ADC, low noise, high noise and
two-stop overexposure. The center 256×256 crop, camera draw and input noise
were identical across candidates. We scored the central 240×240.

The second bottleneck block (`m_body.1`) minimized the worst mean loss
across the four conditions. The fourth residual block in the second encoder
stage (`m_down2.3`) led on highlight recovery at +0.255 dB, followed by the
fourth block in the third stage (`m_down3.3`) at +0.148 dB. Every single
omission lowered the mean in at least one of the three ordinary conditions.

We locked these choices before evaluating 96 test-split photos, using a
different camera draw per photo. The 120 source IDs and cached pixel hashes
were disjoint across development and confirmation and excluded matches in
the expanded training manifest. The fixed 427-photo study shared six
sources with development and zero with the 96-photo confirmation.
[Plan, source bindings and per-photo measurements](results/v120-block-depth-v1/publication.json)

## What transferred

The table compares each policy with full V120 in CUDA FP16. On ordinary
inputs the first three columns measure unconditional block removal. Both
recovery columns apply the same test-time rule, using at least 1/16 of
sensor samples at 0.98 or above, a positive noise prior, and a median-to-low
WB ratio no greater than two-thirds of a stop. Each eligible tile uses the
named mode. Other tiles use full V120. Results are source means in dB.

| Omission | ADC, 96 | Low noise, 96 | High noise, 96 | Recovery, fixed 427 | Recovery, separate 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Second bottleneck block | −0.129 | −0.118 | −0.154 | −0.180 | −0.095 |
| Fourth block, second encoder stage | −1.031 | −0.825 | −0.533 | +0.351 | −0.308 |
| Fourth block, third encoder stage | −0.175 | −0.231 | −0.217 | −0.070 | +0.003 |
| Both encoder blocks | −1.238 | −1.150 | −0.754 | +0.190 | −0.406 |
| DINO only | −0.064 | −0.059 | −0.098 | +0.155 | +0.115 |

The fixed four-pattern recovery baseline is 25.12659 dB. Of 1,708
overexposed observations, 1,636 qualify. The second-stage encoder omission gains
0.351 dB at display ×0.25 and loses 0.319 dB against the bounded target
at nominal display. Omitting both that block and DINO increases the fixed
recovery gain to 0.472 dB, while the nominal-display loss grows to 0.357 dB.
On the separate panel the combined recovery change is −0.224 dB.

Seventy of the 96 overexposed crops qualify. The paired 95% photo-bootstrap
interval for the leading encoder omission is −0.519 to −0.117 dB. For the
existing DINO-only bypass it is +0.031 to +0.186 dB. Two ordinary high-noise
crops also qualified. DINO bypass lost up to 4.20 dB on those two, so broad
sensor clipping alone can be a poor reason to omit context on an ordinary
high-noise exposure. The camera panels and six other canonical conditions
were outside this scoped ablation. [Numerical summary](results/v120-block-depth-v1/summary.json)

## 102 MP speed and standing GFX comparisons

We built a separate TensorRT hidden engine for each shortened network,
sharing the full V120 DINO engine and 512/64 geometry. On DSCF3879, every
arm restored all 520 tiles in four-tile batches with FP32 blending. The
test rotated execution order within each batch. The full-model accumulator
reproduced every stored channel code in the existing cached CLI TIFF.
Intervals below resample five-batch blocks. They describe these engine
builds on the GB10. [Paired timings and engine identities](results/v120-block-depth-v1/speed.json)

| TensorRT FP16 path | All 130 tile batches | Reduction vs full (95% interval) |
| --- | ---: | ---: |
| Full V120 | 18.32 s | — |
| Omit second bottleneck block | 18.03 s | 1.58% (1.29–1.87%) |
| Omit fourth block in second encoder stage | 18.09 s | 1.27% (0.82–1.78%) |

A separate 15-repeat CUDA-event profile of full V120 on four native
512-pixel tiles measured a median 133.03 ms forward. The compiled hidden
trunk used 76.53 ms. DINO and pyramid fusion used 23.86 ms together, the
output RGB convolution 8.20 ms and the measurement projection 5.51 ms.
[Component timings](results/v120-block-depth-v1/profile.json)

In DSCF3879 at ×4, both omissions kept the sky smooth and coarse fence
connected. The bottleneck omission shifted the foliage toward yellow-green.
The building truss remained soft. On the separate DSCF3842 train cab at
×16 the nominal left mesh nearly disappeared with all three models. The
transferred profile showed stronger diagonals on the right after the encoder
omission, but still missed crossings. The blue speck on the left remained.
The ISO100 AHD images are separately exposed qualitative references. Each cab
camera JPEG accompanies its corresponding RAF. Aperture, exposure time and
moving subjects differ between exposures.
[Sky](images/v120-block-depth-v1/main-overcast-sky.png) ·
[Building](images/v120-block-depth-v1/main-building-detail.png) ·
[Foliage](images/v120-block-depth-v1/main-foliage.png) ·
[Chain-link fence](images/v120-block-depth-v1/main-chain-link-fence.png) ·
[Nominal left](images/v120-block-depth-v1/mesh-nominal-fine-green-mesh-left.png) ·
[Nominal right](images/v120-block-depth-v1/mesh-nominal-fine-green-mesh-right.png) ·
[Transferred left](images/v120-block-depth-v1/mesh-profile3879-fine-green-mesh-left.png) ·
[Transferred right](images/v120-block-depth-v1/mesh-profile3879-fine-green-mesh-right.png).

## Native highlight crops

The triplets show noisy Malvar, V120 FP16 with the second-stage encoder
omission, and the exact photograph before clipping. We used the greatest
loss and gain on the 96-photo unconditional highlight comparison. Both use a
160×160 native ROI at [48,48] in a 256×256 source crop, exposure ×4,
shot/read 0.00008/2.56e−8, ADC16 with black 0.03, and display ×0.25.
Each comparison uses that photo's own simulated WB, CFA and camera matrix
throughout. [Per-image input settings and provenance](results/v120-block-depth-v1/native.json)

The Portsmouth crane acquired a green cast in the fog when the encoder block
was removed. Four-tile-batch recovery fell 5.96 dB. Source crop
[374,172,256,256]. Photograph by mattbuck, CC BY-SA 4.0.
[Original](https://commons.wikimedia.org/wiki/File:Portsmouth_MMB_36_Harbour_and_the_Spinnaker.jpg) ·
[All variants](images/v120-block-depth-v1/loss-comparison.png)

![Noisy Portsmouth harbor, shortened V120 and exact pre-clipping GT](images/v120-block-depth-v1/loss-triplet.png)

At the basilica, the omission reduced the pink cast on stone and gained
2.33 dB. The paving remained pinker than GT. Source crop
[510,296,256,256]. Photograph by Bernard Gagnon, CC BY-SA 3.0.
[Original](https://commons.wikimedia.org/wiki/File:Basilica_of_St._John_in_Ephesus_06.jpg) ·
[All variants](images/v120-block-depth-v1/gain-comparison.png)

![Noisy basilica paving, shortened V120 and exact pre-clipping GT](images/v120-block-depth-v1/gain-triplet.png)

On the median case, every version rendered the transceiver's white background
lavender. Photograph by Варвара Каминская, CC BY-SA 4.0.
[Original](https://commons.wikimedia.org/wiki/File:Baofeng_UV-5R_transceiver_1.jpg) ·
[Median comparison](images/v120-block-depth-v1/median-comparison.png)

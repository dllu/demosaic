# Native-backbone initialization and learning rates

The original 500-update NAFNet EMA reaches 32.816 dB on the ordinary subset, up from 29.918 at 150 updates. The one-block NAF-X reaches 30.182 dB at 500. Quality and circular-pupil score 37.604 and 37.620 dB on these same 16 photographs and five noisy conditions. On the two exact native crops, NAFNet has started to suppress color noise in the stone façade and train. The roof, windows and branches still have visible grain. Each crop uses the full 256-pixel observation and the same 128-pixel display region at 0 EV. [NAFNet crops](../../results/v11-backbone-gate0/photo-crops-nafnet-000500.png) · [NAF-X crops](../../results/v11-backbone-gate0/photo-crops-nafx-000500.png) · [Full crop provenance](../../results/v11-backbone-gate0/photo-crops-nafnet-000500.json) · [All development measurements](../../results/v11-backbone-gate0/development.json)

## Optimizer and initialization

The original 750-update warmup accumulated 0.0167 in learning rate by update 500. The hybrid RGB weights had 0.00122 RMS at that EMA. Its randomly initialized output convolution has 0.0340 RMS. In the official SIDD model, the three output-plane weight RMS values are 0.0180, 0.0157 and 0.0184. The coefficient scales depend on the hidden features of each architecture. Actual reconstruction scores provide a common comparison.

The new trajectories use separate AdamW parameter groups. The pretrained trunk reaches 0.0001 after 750 updates. The sensor adapter and fresh hybrid layers have a peak schedule of 0.0004 with 75 updates of warmup. The RGB convolution has a peak schedule of 0.001 with 25 updates of warmup. The extra LR multipliers taper to one by update 4,000, and all groups follow the same cosine schedule thereafter. Each optimizer keeps its own EMA, source archive and resumable state. [Trainer](../../../scripts/train_native_backbone.py)

Before any Bayer optimizer updates, the full X-Restormer RGB head scores 31.197 dB on ordinary photos. The zero-head starting prediction scores 29.859 dB. For NAFNet the full SIDD head gives 29.418 dB and the scaled tanh head gives 30.649 dB. Scaling also changes measured-camera performance. The full SIDD head scores 52.859 dB known and 46.473 dB unseen, versus 47.705 and 44.723 dB after fitting on the training examples. [Original X-Restormer](../../results/v11-backbone-gate0/xrestormer-original-head-control.json) · [Original NAFNet](../../results/v11-backbone-gate0/nafnet-original-head-control.json) · [Scaled NAFNet](../../results/v11-backbone-gate0/nafnet-tanh-calibrated-start.json)

The two pretrained RGB heads retain their learned filters. A scalar fit against normalized signed-GAT residuals gives 0.5593 for X-Restormer, 0.2577 for the original NAFNet feature transform, and 0.1415 for the alternate NAFNet transform. The hybrid has new 32-channel final features. Its existing 3×3 output convolution and bias receive a ridge fit. The one-block and two-block hybrids start with the same fitted weights. Calibration uses 96 training examples and reserves 32 more training examples for checking the fit. None of these examples come from the evaluation panels. All 399.89 GB of binned QI training sources passed file verification. [Calibration and held-back errors](../../results/v11-backbone-gate0/warm-calibration/) · [QI verification](../../results/v11-backbone-gate0/full-training-photo-verification.json)

### Matched optimizer comparisons

After 50 AdamW updates on the same 1,600 optimizer examples, NAFNet gains 1.729 dB on ordinary photos with the scaled head and grouped learning rates. Fifteen of the 16 photos improve when averaging each photo’s five conditions. NAF-X gains 0.244 dB and improves all 16. Its fitted initialization alone scores 29.788 dB. The warm hybrid’s ADC-only score falls to 29.374 dB at step 50. Both warm runs also used the 128 training examples in the head calibration. [Matched learning curves and optimizer histories](../../results/v11-backbone-gate0/development.json) · [Hybrid before AdamW](../../results/v11-backbone-gate0/nafx-tanh-calibrated-start.json)

| Learner | Ordinary photo PSNR at 50 | RGB head EMA weight RMS | Cumulative head LR |
| --- | ---: | ---: | ---: |
| NAFNet, zero head | 29.865 dB | 0.0000200 | 0.000170 |
| NAFNet, scaled tanh head | 31.594 dB | 0.00845 | 0.037737 |
| NAF-X, zero head | 29.865 dB | 0.0000264 | 0.000170 |
| NAF-X, fitted head | 30.109 dB | 0.00134 | 0.037737 |
| NAF-X, fitted head and two blocks | 30.117 dB | 0.00135 | 0.037737 |

The revised NAFNet reduces speckling in the dark train windows and the Paris stonework at the matched update. The warm hybrid still shows prominent chroma grain. Both native crops use independent, exact targets from before simulated acquisition. [Coordinates, source credits, noise and hashes](../../results/v11-backbone-gate0/photo-crops-nafnet-vs-nafnet-warm-vs-nafx-vs-nafx-warm-000050.json)

![Registered native photo crops at 50 updates, including the zero-head and revised learners](../../results/v11-backbone-gate0/photo-crops-nafnet-vs-nafnet-warm-vs-nafx-vs-nafx-warm-000050.png)

## NAF feature range and gradients

In the SIDD initialization, 1.62% of sampled final features had a tanh derivative below 0.01. On the original 500-update NAFNet, the same symptom was much rarer. A separate replay measured the actual restoration-loss gradient on 80 training examples across ordinary photos, registered camera pairs, native camera images, PixelShift and flats. The final tanh transmitted 97.57% of incoming gradient RMS on average over 20 minibatches. Only 0.035% of final features had slopes below 0.01, carrying 0.029% of incoming gradient energy. This locates the attenuation in a small tail at these weights. [Per-batch activations, gradients and losses](../../results/v11-backbone-gate0/nafnet-000500-gradients.json)

At fixed weights, moving the last feature transform to FP32 asinh raised average gradient transmission to 98.73%. Asinh continues to grow logarithmically for large features. The experiment keeps the earlier stage bounds and the signed RGB skip. The fitted asinh donor had slightly higher error on the 32 reserved calibration examples, so its separate training trajectory is needed to evaluate the tradeoff. [Asinh and depth implementations](../../../src/demosaic/backbones/native_warm.py)

## Hybrid depth and local GPU scheduling

Adding a second gated block to each of the three shallow encoder and decoder stages increases the parameter count from 20.260M to 20.473M. The six added blocks start at the identity and can learn through their residual scales. Whole-model eager FP16 latency at 1024 pixels rose from 301 to 437 ms on the GB10. At 256 pixels, resident batch-32 training fell from 13.73 to 10.96 images/s. The 19–20 second full RAW timing belongs to the single-block 500-update EMA. [Two-block measurements](../../results/v11-backbone-gate0/nafx-two-bounded.json) · [Single-block full export](../../results/v11-backbone-gate0/nafx-000500-raw-timing.json)

Training now rotates by active GPU seconds, targeting approximately four minutes per optimizer slice. An X-Restormer slice advances fewer updates than a NAFNet or NAF-X slice. Each learner exports and evaluates milestones independently. The original and revised base architectures have 80k schedules. The asinh and second-block comparisons have 2k pilot budgets on the same 80k LR curve. On a shared GPU the more expensive model can make progress without holding every faster model at its last common update. [Local scheduler and per-run shares](../../../scripts/run_native_bakeoff.py) · [Learning curves](../../results/v11-backbone-gate0/development.png)

# Measured optimizer throughput on the native backbones

Recorded: 2026-12-06T15:44:22-08:00 (America/Los_Angeles).

The one-block warm NAF-X took 0.651 seconds per 32-image photo update across 88 warmed updates, compared with 2.001 seconds across 195 earlier updates. Grouping pairs of four-image draws for the neural forward preserves their separate highlight reductions. Two fixed-batch replays found 0.078% and 0.169% full-gradient differences under BF16. NAFNet showed no speed gain on the same inputs and keeps four images per forward. [Timing, gradients and source-bound optimizer history](../docs/comparisons/unified-frame/native-optimizer.md#time-per-optimizer-update-on-gb10)

The respective one- and two-block hybrids still differ by only 0.0007 dB after 150 updates. Tanh NAFNet leads asinh by 0.195 dB at the same point, while asinh retains slightly more real cab-wire contrast and gives a narrower star transition. The native comparisons use both established conditioning profiles and independent ISO 100 captures. [Hybrid depth and both fence boards](../docs/comparisons/unified-frame/native-optimizer.md#hybrid-depth-and-local-gpu-scheduling) · [NAFNet feature range](../docs/comparisons/unified-frame/native-optimizer.md#naf-feature-range-and-gradients)

At 150 updates the trained NAFNet RGB head alone gives 31.114 dB on the original features, while the trained features alone give 30.661 dB with their initial head. Their jointly trained combination gives 32.620 dB. NAF-X has a 0.746 dB loss when its trained head is placed on the initial features. [Fixed-weight head swaps](../docs/comparisons/unified-frame/native-optimizer.md#how-much-of-the-gain-comes-from-the-rgb-head)

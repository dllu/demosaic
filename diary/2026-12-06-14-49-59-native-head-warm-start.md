# Native head warm-start and independent GPU scheduling

Recorded: 2026-12-06T14:49:59-08:00 (America/Los_Angeles).

Verified the 500-update LR sum, donor weight scale and loss-gradient attenuation, then started new independent trajectories. The pretrained NAFNet head with tanh retains 0.2577 of the official weights, the asinh comparison uses 0.1415, and X-Restormer uses 0.5593. NAF-X has a new fitted RGB convolution. Its two-block comparison starts with the same prediction as its one-block counterpart.

The scheduler now slices optimizer time by measured throughput. Full schedules can progress independently, with preserved optimizer and EMA state at each yield. On the original 500-update NAFNet, the bounded final transform passes 97.57% of incoming gradient RMS on the measured tasks. The original NAFNet reached 32.816 dB on the ordinary subset. The two-block hybrid adds 0.213M parameters but increased eager 1024 latency by 45%. Completed real-image TensorRT parity and grid checks on the original hybrid at 500. [Methods and source-bound results](../docs/comparisons/unified-frame/native-optimizer.md) · [Registered deployment boards](../docs/results/v11-backbone-gate0/nafx-000500-deployment/) · [Full-panel history](../docs/performance-history.md)

At 50 AdamW updates, the scaled NAFNet gains 1.729 dB over its original 29.865 dB on the fixed 16 photos. The fitted one-block hybrid gains 0.244 dB. The second block adds 0.008 dB at the same early update. The original donor head before AdamW favors different domains from the scaled one, particularly for NAFNet’s measured-camera scenes.

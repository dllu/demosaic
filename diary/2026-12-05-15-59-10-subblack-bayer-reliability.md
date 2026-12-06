# Measured sub-black Bayer reliability and camera projection

Recorded: 2026-12-05T15:59:10-08:00 (America/Los_Angeles).


A calibrated camera projection completed 7,000 updates on the L4 in 8,213 training seconds. Blind photo/known/unseen PSNR reached 36.8235/54.1898/53.3918 dB. Its smooth platform sky and 4.60% crossing transfer accompany nearly absent nominal left cab wires. Reviewed the exact targets, both cab priors and JPEGs, the main platform, three IFC priors, plaque and three additional cameras. [Report](../docs/comparisons/unified-frame/read-likelihood.md) · [118-endpoint chart](../docs/performance-history.md) · [Platform review map](../docs/gfx-qualitative.md) · [Cab review map](../docs/gfx-green-mesh.md)

On disjoint admitted camera pairs the one-sided read mixture cut MSE by 16.78 dB on 2,611 rare deeply negative codes. The same-weight input ablation removes the most conspicuous black cab pit. It keeps the weaker left wire at 40%, retains extra texture inside the larger diamonds and still trails Quality on photo and unseen-camera development PSNR. [Native comparison](../docs/results/read-likelihood-1500/cab-pits.png) · [Registered measurements](../docs/results/read-likelihood-1500/equivalence-and-pits.json)

The paired-optics and read-likelihood trajectories share the exact 500-update FP32 model, EMA, semantic head and Adam slots. A further training fork draws independently terminated materials and supervises their unobserved directional continuation. A matched optimizer study measures whether balancing the ordinary and optics gradients helps both tasks. None of the held-out photographic references or their siblings enter these training objectives. [Directional supervision](../scripts/coupled_sensor_training.py) · [Training-only gradient measurements](../docs/results/read-likelihood-1500/training-gradient-study.json)

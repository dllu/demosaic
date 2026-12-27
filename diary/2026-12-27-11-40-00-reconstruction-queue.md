# Queue reconstruction studies after the FiLM pilot

Recorded: 2026-12-27T11:40:00-08:00 (America/Los_Angeles).

The [reconstruction queue](../docs/nafnet-detail.md#reconstruction-queue) is armed at `aca03295`. I verified that Fade still owns the training lock, the pilot service holds the queue lock and the new service waits on it without a GPU allocation. The original Fade, Balance and FiLM recipes match their pinned copies at `e43f4795`. The [supervisor](../scripts/run_nafnet_reconstruction.py) checks all three checkpoint and review bindings after the pilots finish. The shared pause and resume controls apply.

The [pooling probe](2026-12-27-11-04-23-nafnet-pooling-probe.md) motivates Multiscale. Profiles adds linear row and column excursions at the base and final output, with synthetic strokes and edges passed through the optics simulator. Sustain uses the same Directional teacher and FiLM initialization, restores ordinary photo sampling and extends training to 48k. Its block screen uses 32 training photos for ranking and 32 others for confirmation. I checked the sampler keys against the release manifest and found 64 distinct source IDs. None of the fixed evaluation scenes enters the ranking.

All 75 focused tests passed, including the simulated handoff after interruption. CPU gradient checks passed on repeated reads, fine lattices and optical charts. A step-zero model constructed from Directional weights gave identical predictions after checkpoint reload. The 384 px ONNX graph passed validation with the expected pooling windows and FiLM input. The GPU preflight, training, evaluations, native inspection and deployment timings are pending. The public modes are unchanged.

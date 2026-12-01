# Timed V112 with the shipping mixed-precision inference settings

Recorded: 2026-11-30T16:36:20-08:00 (America/Los_Angeles).


Measured one complete DSCF3842 linear TIFF export per model in fresh processes using the installed release wheel. The historical V112 checkpoint used Quality’s 512/64, batch-four mixed-precision policy. V112 took 31.82 seconds wall time, Fast 9.27 and Quality 34.20. All three reopened as 11662×8746×3 uint16 images. Fast and Quality reproduced their earlier TIFF hashes. [Camera comparison](../docs/comparisons/fence-replay.md#what-the-earlier-checkpoints-recover) · [Timing record](../docs/comparisons/v112-timing.json)

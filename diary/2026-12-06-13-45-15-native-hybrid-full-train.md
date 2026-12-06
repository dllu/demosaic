# Add the coarse-attention hybrid to the local full trains

Recorded: 2026-12-06T13:45:15-08:00 (America/Los_Angeles).


The first hardware test of a 20.26M-parameter NAF-X U-Net took 0.305 s per 1024-pixel tile in eager FP16 on the GB10. Moving attention to the eighth- and sixteenth-resolution feature grids reduced this from 4.79 s for full X-Restormer. The distant-lamp response stayed at zero. The hybrid joins the 80k-update local queue with the same sensor stem, loss, training examples and EMA policy. [Backbone comparison](../docs/comparisons/unified-frame/native-backbones.md) · [Hardware receipt](../docs/results/v11-backbone-gate0/nafx-prototype.json)

At 50 updates X-Restormer and native NAFNet showed colored noise on stonework and around the train in the two exact-target development scenes. Their ordinary-photo PSNR remained within 0.02 dB of the zero-head control. The source audit places all 427 primary photos and all 512 six-read photos in the QI validation split. [Native crop board](../docs/results/v11-backbone-gate0/photo-crops-000050.png) · [Source audit](../docs/results/v11-backbone-gate0/source-splits.json)

Default block compilation sped up the photographic and paired-camera objectives. Relative gradient differences reached 13% and 46% respectively, even though the forward values agreed closely. The optimizer keeps its eager kernels until a measured alternative passes the matched gradient comparison. Full-panel history and final native reviews remain pending for these three schedules.

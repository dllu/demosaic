# Reduce Bayer padding overhead on 100 MP frames

Recorded: 2026-11-29T21:08:34-08:00 (America/Los_Angeles).

The Bayer padding path copies the original interior once and extends the last complete CFA cell at the right and bottom. Six pairs on each of three 100 MP RAWs reproduced every padded FP32 value and took 15–17 ms median with the new path, down from 109–124 ms. Two full mixed-policy TIFFs matched the earlier exports. Inference alignment, blending and fast-profile tests passed all 75 cases. Updated the older binned and packed speed reports to point to native retraining and corrected the 1k shading timing label. [Measurements](../docs/native-output-precision.md) · [Native training](../docs/native-corpus-100k.md)

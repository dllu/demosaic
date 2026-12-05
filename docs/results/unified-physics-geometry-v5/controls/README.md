# Blind registration before end-to-end training

The frozen control loads every tensor from the calibrated EMA, with its existing lens estimator and RGB decoder. The only inference change is the incoming Bayer displacement measurement when a calibration is absent. The evaluated control export has SHA256 `72d927f88b3eedff66c8dbaacd3e29a1dae63288646dce9e66664bfc8d8b3501`. With a supplied prior both paths give identical predictions. The whole end-to-end experiment starts from the same calibrated parent and trains all parameters. [Training and native review](../../../comparisons/unified-physics/README.md)

| Control | Calibrated | Same weights with Bayer measurement |
|---|---:|---:|
| Red / blue error with real simulated shifts, pixels | 0.771 / 0.863 | 0.508 / 0.600 |
| Blind linear PSNR on those 96 photos | 24.33 dB | 24.45 dB |
| Mean false red / blue motion with zero CA, pixels | 0.040 / 0.035 | 0.150 / 0.158 |
| False red / blue motion on color edges, pixels | 0.039 / 0.036 | 0.165 / 0.172 |
| Blind PSNR on the 96 zero-CA photos | 44.09 dB | 43.56 dB |
| Same zero-CA photos with correct supplied prior | 44.10 dB | 44.10 dB |

A separate training-only diagnostic on 1,920 exposures first established the sign of the computation. Over its eight noise profiles the average red/blue error was 0.852 pixel for a zero field, 0.588 for the measured field and 1.206 for the reversed measurement. These are training diagnostics. The table uses held-out photographs with independent draws for the mixed-field and zero-field tests. 4 source photographs occur in both panels. [Training diagnostic](training-fields.json) · [Held-out mixed field](frozen-measurement.json) · [Held-out zero field](frozen-zero-ca.json) · [Parent on mixed fields](../../unified-physics-calibrated-v3/lens-estimates.json) · [Parent on zero fields](../../unified-physics-calibrated-v3/zero-ca.json)

## Affine normalization and weak mesh

With all weights and optics fixed, multiplying the calibrated parent’s reversible normalization span by two raises nominal left-cab contrast from 36.8/28.9% to 42.0/37.1%. The overcast sky’s high-pass green/chroma rises from 29.9/27.9 to 63.2/64.5 DN16. Halving the span weakens both cab directions. The experiment uses the same tiled RAW input, coordinates and noise conditioning throughout. Unit scale reproduces the published cab measurements. The public policy uses its trained scale. [All 20 evaluations](normalization-scale.json) · [Exact control program](normalization-scale.py.gz)

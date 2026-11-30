# Full-budget native Corpus retraining

Recorded: 2026-11-29T17:38:46-08:00 (America/Los_Angeles).

Started the [native Corpus study](../docs/native-corpus-100k.md) from Corpus 100k EMA at the full 100,000-update, batch-16 horizon. The previous fast studies had much smaller training budgets. Training, numerical evaluation and native review are tracked separately in the report.

The first 1k checkpoint finished its [broad numerical and native review](../docs/native-corpus-100k.md#first-1000-updates). Six tracked-source exports took 8.83–9.13 s. Photography improved over fast Corpus, while the cab had severe colored patches and failed crossings. The [chart](../docs/performance-history.md) shows this intermediate point separately from the 100k training target.

A RAW-supported correction to the block means reduced sky mottling while retaining the trained native detail. Eight fresh exports took 9.11–9.51 s. [Exact targets, both GFX reviews and timing](../docs/native-corpus-100k.md#correcting-flat-shading-within-the-export-budget)

The [5k progress review](../docs/native-corpus-100k.md#update-5000) improved 31/32 photo windows against 1k and exported all eight 102 MP cases in under ten seconds. Both real fence reviews exposed visible tile boundaries.

The full 5k evaluation reached 35.472 dB on fixed photos and 54.000/53.506 dB on known/unseen CFA. [Bound checkpoint and chart](../docs/performance-history.md)

The [deployment review](../docs/native-corpus-deployment.md) binds the 5k tile-seam correction, tests on 16+16 reserved exact scenes, real shadow behavior, five additional Hasselblad/Fujifilm RAWs and two above-budget clipping stress inputs.

Restored training at update 7,000 after the first process stopped during a timing pause. The frozen code hash and all audited source draws match. Preserved the first segment records and [replay evidence](../docs/results/native-corpus-100k/resume-007000.json).

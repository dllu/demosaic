# Wikimedia Commons image credits

Two frozen collections contributed to different training runs. Use the table for the checkpoint you are tracing. Each CSV is UTF-8. Import attribution fields as text to preserve contributor names and punctuation.

| Collection | Download | Coverage |
| --- | --- | --- |
| [Corpus v2](../corpus-v2.md) | [117,213 Commons credits](commons-v2.csv.gz) | Photographs in the weighted training split used for the [NAFNet continuation](../nafnet-continuation.md). Includes rescreened images from the earlier collection. |
| [Original Quality Images](../results/native-corpus-100k/step100000/coverage.json) | [95,336 Commons credits](wikimedia-qi.csv.gz) | Fast and Quality used the 90,778 training photos. This CSV also includes 2,303 validation and 2,255 test photos. |

The tables identify creators, titles, source pages, licenses and requested credit lines. Source images were converted to linear light and averaged before cropping and simulating sensor measurements. The corpus-v2 table records each source’s reduction factor and original file hash. The earlier CSV has an optional `photograph_credit` field for [individually reviewed credits](../results/training-target-coverage-source-credits-v2.csv). See each file page for its full history.

The corpus-v2 download expands to the original `release-v1/attribution.csv`. Its SHA256 must match `identity.attribution_sha256` in the [release receipt](../results/corpus-v2-20261207/release.json). The earlier CSV binds to Commons manifest `73bb83775dbd586037af779c4acf39319fd95ac5851bd4ef4c3facb1d3c73c63`.

```sh
gzip -dc commons-v2.csv.gz | sha256sum
gzip -dc wikimedia-qi.csv.gz > wikimedia-qi.csv
```

Camera RAWs have separate records. [Training pipeline](../training-pipeline.md) · [Corpus-v2 attribution export](../../scripts/corpus_v2_freeze.py) · [Original credit export](../../scripts/export_qi_credits.py) · [Credits for the exact-target gallery](../comparisons/unified-stage2/README.md#exact-targets)

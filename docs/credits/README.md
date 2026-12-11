# Wikimedia Commons Quality Image credits

[Download all 95,336 credits as a compressed UTF-8 CSV](wikimedia-qi.csv.gz). Each row is a distinct photograph in the frozen Commons manifest (SHA256 `73bb83775dbd586037af779c4acf39319fd95ac5851bd4ef4c3facb1d3c73c63`) used by Fast and Quality. The split column identifies 90,778 training photos, 2,303 validation photos and 2,255 test photos. The fixed 427-photo benchmark is a separate selection.

The December 10 corpus-v2 release has a separate 117,213-row attribution table beside its training manifest at `/mnt/external/corpus-v2/release-v1/attribution.csv`. It includes the current creator credit, license, source page and processing changes for each admitted photograph. [Corpus-v2 release](../corpus-v2.md) · [Attribution table checksum](../results/corpus-v2-20261207/release.json)

Each row contains the source ID, original title, creator, attribution request, credit line, license, available license URL and Commons file page. The optional `photograph_credit` field adds the project's six individually reviewed credits, including the photographer of a sculpture. Empty fields reflect missing source metadata. Follow the file page for the full attribution and license history.

```sh
gzip -dc wikimedia-qi.csv.gz > wikimedia-qi.csv
```

The project converted photographs to linear light, averaged source pixels and used crops and simulated sensor measurements for training. The CSV covers the Commons photographs. Native and paired RAW data have their own records. [Data pipeline](../training-pipeline.md) · [Training-source manifest binding](../results/native-corpus-100k/step100000/coverage.json) · [Reviewed credits](../results/training-target-coverage-source-credits-v2.csv) · [Rebuild the CSV](../../scripts/export_qi_credits.py)

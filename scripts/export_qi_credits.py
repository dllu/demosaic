"""Export the public credit fields of the photographed-source manifest used by both models."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "docs/results/native-corpus-100k/step100000/coverage.json"
REVIEWED = ROOT / "docs/results/training-target-coverage-source-credits-v2.csv"
FIELDS = (
    "id",
    "split",
    "title",
    "author",
    "photograph_credit",
    "attribution",
    "credit",
    "license",
    "license_url",
    "page_url",
)


def export(manifest, destination):
    binding = json.loads(COVERAGE.read_text())["source_manifest"]
    with manifest.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != binding["sha256"]:
            raise ValueError("Manifest differs from the one bound to the release checkpoints")
    with REVIEWED.open(newline="") as reviewed:
        corrections = {r["source_id"]: r["photograph_credit"] for r in csv.DictReader(reviewed)}
    with manifest.open() as source:
        photos = [json.loads(line) for line in source]
    ids = {p["id"] for p in photos}
    if len(ids) != len(photos) or not corrections.keys() <= ids:
        raise ValueError("Duplicate photo ID or unmatched reviewed credit")
    with (
        destination.open("wb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.DictWriter(
            stream, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        for row in photos:
            writer.writerow({**row, "photograph_credit": corrections.get(row["id"], "")})
    print(dict(Counter(p["split"] for p in photos)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.manifest, args.destination)

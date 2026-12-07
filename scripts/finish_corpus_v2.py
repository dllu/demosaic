"""Finish delivery of the Commons snapshot after discovery, transfer recovery, and review."""

import argparse
import collections
import csv
import gzip
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from corpus_v2_freeze import freeze
from corpus_v2_queue import ROOT, database, lock, sha
from corpus_v2_sampling import CorpusPhotos
from monitor_corpus_v2 import status
from retry_corpus_v2_downloads import recover
from summarize_corpus_v2 import describe


def category_complete(db):
    marker = db.execute("select value from settings where key='categories-complete'").fetchone()
    return bool(
        marker
        and json.loads(marker[0])["candidates"]
        == db.execute("select count(*) from category_sources").fetchone()[0]
    )


def start_roles(roles):
    if roles:
        subprocess.run([sys.executable, "scripts/run_corpus_v2.py", "--only", *roles], check=True)


def validate_review(path):
    decision = json.loads(path.read_text())
    receipt = path.parent / "receipt.json"
    if decision["audit_receipt_sha256"] != sha(receipt):
        raise ValueError("Stale technical review")
    review = json.loads(receipt.read_text())
    if review["per_stratum"] != 50:
        raise ValueError("Expected 50 samples from each stratum")
    for name, digest in review["files"].items():
        if sha(path.parent / name) != digest:
            raise ValueError("Review input differs")
    if set(decision["reviewed_boards"]) != {n for n in review["files"] if n.endswith(".png")}:
        raise ValueError("Incomplete visual audit")
    if not decision["reviewer"] or not decision["findings"]:
        raise ValueError("Unreviewed technical audit")
    return decision


def publish(db, review):
    decision = validate_review(review)
    directory = ROOT / "release-v1"
    with lock(ROOT / "freeze.lock"):
        if not directory.exists():
            freeze(ROOT, directory.name, final=True)
    bound = json.loads((directory / "receipt.json").read_text())
    if not bound["final"]:
        raise ValueError("Unexpected preview")
    for name, digest in bound["files"].items():
        if sha(directory / name) != digest:
            raise ValueError("Snapshot changed")
    sampler = CorpusPhotos(directory)
    with (directory / "attribution.csv").open() as f:
        if sum(1 for _ in csv.DictReader(f)) != bound["photos"]:
            raise ValueError("Attribution coverage differs")
    examples = []
    for i in (0, 1, 9973):
        key, patch = sampler.patch(i, 320)
        examples.append(
            {"position": i, "id": key, "patch_sha256": hashlib.sha256(patch).hexdigest()}
        )
    states = dict(db.execute("select state,count(*) from jobs group by state"))
    replay = ROOT / "recipes/production-before-texture-review/replays.jsonl"
    rechecked = collections.Counter()
    if replay.exists():
        for line in replay.read_text().splitlines():
            previous = json.loads(line)
            r = db.execute(
                "select state,outcome from jobs where id=?", (previous["id"],)
            ).fetchone()
            out = json.loads(r["outcome"] or "{}")
            if (
                r["state"] == "prepared"
                and out.get("source_sha256") != previous["old_outcome"]["source_sha256"]
            ):
                raise ValueError("Replayed original differs")
            rechecked[r["state"]] += 1
    errors = {}
    for state in ("fetch_error", "decode_error", "integrity_error"):
        errors[state] = collections.Counter(
            r[0]
            for r in db.execute(
                "select coalesce(error,json_extract(outcome,'$.reason')) from jobs where state=?",
                (state,),
            )
        )
    receipt = {
        "snapshot_receipt_sha256": sha(directory / "receipt.json"),
        "technical_review_sha256": sha(review),
        "reviewer": decision["reviewer"],
        "human_review": decision.get("human_review", "pending"),
        "queue": states,
        "rechecked_after_noise_calibration": rechecked,
        "failed_sources": errors,
        "collections": [
            dict(r)
            for r in db.execute(
                "select category,examined,admitted,finished from categories order by category"
            )
        ],
        "seed": 20261207,
        "patch_size": 320,
        "verified_draws": examples,
    }
    measurements = ROOT / "source-checks.jsonl.gz"
    tmp = ROOT / ".source-checks.tmp"
    with (
        tmp.open("wb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", compresslevel=3, mtime=0) as stream,
    ):
        distribution = describe(directory, db, evidence=stream)
    tmp.replace(measurements)
    tmp = ROOT / ".distribution.json.tmp"
    tmp.write_text(json.dumps(distribution, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(ROOT / "distribution.json")
    for name in ("manifest.jsonl", "attribution.csv", "receipt.json"):
        link = ROOT / name
        target = Path(directory.name) / name
        if link.is_symlink() and link.readlink() == target:
            continue
        link.symlink_to(target)
    receipt["audit_files"] = {p.name: sha(p) for p in (measurements, ROOT / "distribution.json")}
    tmp = ROOT / ".completion.json.tmp"
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    tmp.replace(ROOT / "completion.json")


def finish(watch, review):
    db = database(ROOT)
    while True:
        stat = status()
        units = stat["units"]
        states = stat["states"]
        needs = {
            "categories": not category_complete(db),
            "fetch": states["pending"],
            "prepare": states["ready"] + states["local"],
            "content": states.get("prepared", 0) - stat["semantic_screened"],
            "media": states.get("prepared", 0) - sum(stat["commons_media_reviews"].values()),
        }
        # A normal successful unit is removed by systemd. Restore it if later
        # discovery or a reconciled transfer creates work after an earlier drain.
        start_roles(
            [k for k, n in needs.items() if n and f"demosaic-corpus-v2-{k}.service" not in units]
        )
        if not any(needs.values()):
            recover(Path("../pupphoto"))
            if not db.execute("select 1 from jobs where state='pending' limit 1").fetchone():
                if review.is_file():
                    publish(db, review)
                    return
                print("Waiting for the source-bound visual audit", flush=True)
        if not watch:
            raise SystemExit("Discovery, transfers, screening or visual review still in progress")
        time.sleep(120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument(
        "--review", type=Path, default=ROOT / "audit/technical-review-150/visual-review.json"
    )
    a = ap.parse_args()
    with lock(ROOT / "finish.lock"):
        finish(a.watch, a.review)

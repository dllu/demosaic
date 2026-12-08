"""Publish a reproducible, train-only photo snapshot with measured sampling probabilities."""

import argparse
import collections
import csv
import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from corpus_v2_queue import ROOT, database, lock, sha

from demosaic.prepare import free_license

SEED = 20261207


def license_agrees(row):
    name = row["license"]
    if not free_license(name):
        return False
    url = urlsplit(row.get("license_url") or "")
    if name == "Public domain" and not url.netloc:
        return True
    if url.hostname != "creativecommons.org":
        return False
    if name == "Public domain":
        return url.path.startswith("/publicdomain/")
    if name == "CC0":
        return url.path.startswith("/publicdomain/zero/1.0")
    words = name.lower().split()
    return url.path.rstrip("/").split("/")[:4] == ["", "licenses", words[1], words[2]]


def author_text(text):
    # The author and all surrounding reuse instructions must agree verbatim.
    # These two editorial changes occurred in Commons' live credit templates.
    text = text.replace(
        "terms of the licenses listed here not appropriate.",
        "terms of the licenses listed here are not appropriate.",
    )
    return re.sub(r"\(CC-BY(-SA)?-(\d\.\d)\)", r"(CC BY\1 \2)", text)


def attribution_agrees(old, new):
    if any(old.get(k) != new.get(k) for k in ("license", "license_url", "attribution", "credit")):
        return False
    a, b = old.get("author"), new.get("author")
    return bool(a and b and (a == b or author_text(a) == author_text(b)))


def current_source(meta, evidence):
    if any(meta[k] != evidence[k] for k in ("page_id", "sha1_hex")) or not attribution_agrees(
        meta, evidence
    ):
        raise ValueError("Current Commons source or author does not match the acquisition record")
    return {**meta, **{k: evidence[k] for k in ("author", "title", "page_url")}}


def train_unique(rows):
    # Four 16-bit blocks. A 64-bit distance <= 6 implies at least one block
    # differs by <= 1 bit; verify the complete hash before withholding a row.
    buckets = collections.defaultdict(list)
    retained = []
    duplicates = []
    for row in rows:
        fingerprints = row["_out"]["hashes"]
        found = None
        for channel, h in enumerate(fingerprints):
            candidates = set()
            for n in range(4):
                part = (h >> (16 * n)) & 65535
                for b in [part, *[part ^ (1 << i) for i in range(16)]]:
                    candidates.update(buckets.get((channel, n, b), ()))
            for index in sorted(candidates):
                other = retained[index]
                if (h ^ other["_out"]["hashes"][channel]).bit_count() <= 6:
                    found = other["id"]
                    break
            if found:
                break
        if found:
            duplicates.append((row["id"], found))
            continue
        for channel, h in enumerate(fingerprints):
            for n in range(4):
                buckets[channel, n, (h >> (16 * n)) & 65535].append(len(retained))
        retained.append(row)
    return retained, duplicates


def cluster(vectors):
    count = len(vectors)
    k = min(256, max(1, count // 32))
    rng = np.random.default_rng(SEED)
    sample = vectors[rng.choice(count, min(count, 8192), replace=False)]
    centers = sample[rng.choice(len(sample), k, replace=False)].copy()
    for _ in range(20):
        labels = (sample @ centers.T).argmax(axis=1)
        new = np.zeros_like(centers)
        np.add.at(new, labels, sample)
        norm = np.linalg.norm(new, axis=1)
        nz = norm > 0
        new[nz] /= norm[nz, None]
        new[~nz] = centers[~nz]
        if np.allclose(new, centers, atol=1e-5):
            break
        centers = new
    labels = np.concatenate(
        [
            (part @ centers.T).argmax(axis=1)
            for part in np.array_split(vectors, max(1, count // 1024))
        ]
    )
    return labels, centers


def probabilities(authors, quality, labels, tiers):
    _, author = np.unique(authors, return_inverse=True)
    n_author = np.bincount(author)
    n_cluster = np.bincount(labels)[labels]
    density = np.clip((len(labels) / len(np.unique(labels)) / n_cluster) ** 0.5, 0.25, 4)
    # Category-targeted imagery gets a modest boost after its own quality and
    # overlap checks. Returning old targets receive the same quality weighting.
    source = np.array([1.35 if tier == "Commons category" else 1.0 for tier in tiers])
    weights = quality * n_author[author] ** -0.7 * density * source
    mass = np.bincount(author, weights)
    cap = max(0.005, 1 / len(mass))
    # Solve sum(min(cap, scale*mass))=1 by water filling. Inside-author
    # probability ratios remain unchanged when an author hits the cap.
    fixed = np.zeros(len(mass), dtype=bool)
    shares = np.zeros(len(mass))
    while not fixed.all():
        remaining = ~fixed
        shares[remaining] = mass[remaining] / mass[remaining].sum() * (1 - shares[fixed].sum())
        high = remaining & (shares > cap + 1e-14)
        if not high.any():
            break
        shares[high] = cap
        fixed |= high
    prob = weights * shares[author] / mass[author]
    if (
        not np.isclose(prob.sum(), 1)
        or prob.min() <= 0
        or np.bincount(author, prob).max() > cap + 1e-10
    ):
        raise ValueError("Invalid author-capped sampling probabilities")
    return prob, density, source, cap


def freeze(root, label, final):
    destination = root / label
    if destination.exists():
        raise FileExistsError(destination)
    db = database(root)
    db.execute("begin")
    states = dict(db.execute("select state,count(*) from jobs group by state"))
    media_exists = db.execute(
        "select 1 from sqlite_master where type='table' and name='media_review'"
    ).fetchone()
    media_count = (
        db.execute("select count(*) from media_review").fetchone()[0] if media_exists else 0
    )
    sql = """select jobs.id,jobs.metadata,jobs.factor,jobs.outcome,content.vector,content.cache_sha256,
           content.withheld,MEDIA_DECISION as media_decision, MEDIA_EVIDENCE as live_source
           from jobs join content on jobs.id=content.id
           MEDIA_JOIN where jobs.state='prepared' order by jobs.id"""
    sql = (
        sql.replace(
            "MEDIA_JOIN",
            "left join media_review on media_review.id=jobs.id" if media_exists else "",
        )
        .replace("MEDIA_DECISION", "media_review.decision" if media_exists else "'unreviewed'")
        .replace("MEDIA_EVIDENCE", "media_review.page_evidence" if media_exists else "null")
    )
    rows = []
    blocked = collections.Counter()
    for item in db.execute(sql):
        if media_exists and item["media_decision"] != "eligible":
            blocked[item["media_decision"] or "media review pending"] += 1
            continue
        meta = json.loads(item["metadata"])
        if media_exists:
            meta = current_source(meta, json.loads(item["live_source"]))
        out = json.loads(item["outcome"])
        if item["withheld"]:
            blocked["content-neighbour"] += 1
            continue
        if not license_agrees(meta):
            blocked["license URL/name"] += 1
            continue
        if out["cache_sha256"] != item["cache_sha256"]:
            raise ValueError("Embedding target changed")
        rows.append(
            {
                "id": item["id"],
                "_metadata": meta,
                "_out": out,
                "_author": " ".join(meta["author"].casefold().split()),
                "bin_factor": item["factor"],
                "_vector": item["vector"],
            }
        )
    settings = dict(db.execute("select key,value from settings"))
    embedded = db.execute("select count(*) from content").fetchone()[0]
    db.commit()
    if final and (
        any(states.get(s, 0) for s in ("ready", "local", "pending"))
        or embedded != states.get("prepared", 0)
        or not media_exists
        or media_count != states.get("prepared", 0)
    ):
        raise ValueError("Both acquisition and source checks must finish for a final freeze")
    if not rows:
        raise ValueError("No eligible photos")
    # Prefer cleaner near-duplicate family members; use source ID only to break ties.
    rows.sort(key=lambda r: (-r["_out"]["quality_weight"], r["id"]))
    rows, duplicates = train_unique(rows)
    rows.sort(key=lambda r: r["id"])
    vectors = np.stack([np.frombuffer(r.pop("_vector"), dtype="<f4") for r in rows])
    labels, centers = cluster(vectors)
    authors = [r["_author"] for r in rows]
    tiers = [r["_metadata"].get("source_pool", "Commons QI") for r in rows]
    quality = np.array([r["_out"]["quality_weight"] for r in rows])
    prob, density, source, cap = probabilities(authors, quality, labels, tiers)
    temporary = Path(tempfile.mkdtemp(prefix="." + label + "-", dir=root))
    try:
        with (
            (temporary / "manifest.jsonl").open("w") as out_file,
            (temporary / "attribution.csv").open("w", newline="") as att,
        ):
            fields = [
                "id",
                "title",
                "author",
                "license",
                "license_url",
                "attribution",
                "credit",
                "page_url",
                "original_url",
                "source_sha256",
                "changes",
            ]
            writer = csv.DictWriter(att, fieldnames=fields)
            writer.writeheader()
            for i, r in enumerate(rows):
                meta = r["_metadata"]
                out = r["_out"]
                cache = Path(out["cache"])
                if sha(cache) != out["cache_sha256"]:
                    raise ValueError(f"Invalid array {r['id']}")
                fields_out = {
                    k: meta.get(k) for k in fields if k not in ("id", "source_sha256", "changes")
                }
                fields_out.update(
                    id=r["id"],
                    source_sha256=out["source_sha256"],
                    changes=f"ICC/sRGB decode, linear {r['bin_factor']}x{r['bin_factor']} area bin, RGB16",
                )
                writer.writerow(fields_out)
                record = {
                    **fields_out,
                    "sha1_hex": r["id"],
                    "split": "train",
                    "dtype": "uint16",
                    "color_space": "linear-sRGB",
                    "cache": str(cache),
                    "cache_sha256": out["cache_sha256"],
                    "shape": out["shape"],
                    "bin_factor": r["bin_factor"],
                    "width": meta["width"],
                    "height": meta["height"],
                    "source_pool": tiers[i],
                    "category": meta.get("category"),
                    "quality_weight": quality[i],
                    "cluster": int(labels[i]),
                    "cluster_weight": density[i],
                    "tier_weight": source[i],
                    "sampling_probability": prob[i],
                }
                out_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        np.save(temporary / "cluster-centers.npy", centers, allow_pickle=False)
        (temporary / "duplicate-families.json").write_text(json.dumps(duplicates))
        weights = collections.Counter()
        for author, weight in zip(authors, prob, strict=True):
            weights[author] += weight
        receipt = {
            "snapshot": label,
            "final": final,
            "created_utc": datetime.now(UTC).isoformat(),
            "settings": settings,
            "observed_queue": states,
            "embedded": embedded,
            "current_commons_media_reviews": media_count,
            "held_out_by_freeze": blocked,
            "near_duplicates": len(duplicates),
            "photos": len(rows),
            "authors": len(weights),
            "effective_sample_size": float(1 / sum(prob**2)),
            "maximum_author_share": max(weights.values()),
            "top_ten_author_share": sum(w for _, w in weights.most_common(10)),
            "author_cap": cap,
            "author_exponent": 0.7,
            "semantic_clusters": len(centers),
            "seed": SEED,
            "tiers": dict(collections.Counter(tiers)),
            "bin_factors": dict(collections.Counter(r["bin_factor"] for r in rows)),
            "files": {p.name: sha(p) for p in temporary.iterdir()},
            "generator_sha256": sha(__file__),
        }
        (temporary / "receipt.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        )
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(
        f"{len(rows)} photos, {len(weights)} authors, ESS {receipt['effective_sample_size']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    if not args.label.isascii() or not args.label.replace("-", "").isalnum():
        ap.error("Use an alphanumeric/hyphen snapshot name")
    with lock(ROOT / "freeze.lock"):
        freeze(ROOT, args.label, args.final)

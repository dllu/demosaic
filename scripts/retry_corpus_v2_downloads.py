"""Reconcile failed transfers against current Wikimedia file metadata, once per source."""

import argparse
import collections
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from corpus_v2_freeze import license_agrees
from corpus_v2_queue import ROOT, SCENES, database, lock
from quarantine_commons_series import matching_rules, validate_policy


def eligible(old, fresh, rules):
    if fresh is None:
        return "page unavailable"
    keys = (
        "page_id",
        "sha1_hex",
        "byte_size",
        "width",
        "height",
        "mime_type",
        "author",
        "license",
        "license_url",
        "credit",
        "attribution",
    )
    if any(old.get(k) != fresh.get(k) for k in keys):
        return "identity, attribution or rights changed"
    u = urlsplit(fresh.get("original_url") or "")
    if (
        not fresh.get("eligible")
        or not license_agrees(fresh)
        or (u.scheme, u.hostname) != ("https", "upload.wikimedia.org")
    ):
        return "invalid source or license"
    if SCENES.search(fresh["title"]) or matching_rules(fresh["title"], rules):
        return "reserved series"
    return "requeued"


def recover(pupphoto):
    sys.path.insert(0, str(pupphoto.resolve()))
    from download_quality_images import EXTMETADATA_FIELDS, client_from_config, record_from_page

    rules = validate_policy(
        json.loads(Path("configs/commons-development-series-exclusions-20261017.json").read_text())
    )
    db = database(ROOT)
    db.execute("""create table if not exists transfer_review (
        id text primary key, utc text not null, original_error text,
        original_metadata text not null, fresh_metadata text, decision text not null)""")
    db.commit()
    client = client_from_config(pupphoto / "config.toml", True)
    counts = collections.Counter()
    try:
        while True:
            batch = db.execute("""select id,metadata,error from jobs where state='fetch_error'
                and not exists(select 1 from transfer_review where transfer_review.id=jobs.id)
                order by id limit 25""").fetchall()
            if not batch:
                break
            rows = [(r, json.loads(r["metadata"])) for r in batch]
            response = client.request(
                action="query",
                pageids="|".join(str(m["page_id"]) for _, m in rows),
                prop="imageinfo",
                iiprop="url|size|mime|mediatype|sha1|timestamp|extmetadata",
                iiextmetadatalanguage="en",
                iiextmetadatafilter="|".join(EXTMETADATA_FIELDS),
            )
            fresh = {
                p["pageid"]: record_from_page(p, 0)
                for p in response.get("query", {}).get("pages", [])
                if "pageid" in p and p.get("imageinfo")
            }
            with db:
                for row, previous in rows:
                    current = fresh.get(previous["page_id"])
                    decision = eligible(previous, current, rules)
                    db.execute(
                        "insert into transfer_review values (?,?,?,?,?,?)",
                        (
                            row["id"],
                            datetime.now(UTC).isoformat(),
                            row["error"],
                            row["metadata"],
                            json.dumps(current) if current else None,
                            decision,
                        ),
                    )
                    if decision == "requeued":
                        previous.update(
                            {k: current[k] for k in ("original_url", "page_url", "title")}
                        )
                        db.execute(
                            """update jobs set state='pending',metadata=?,error=null
                            where id=? and state='fetch_error'""",
                            (json.dumps(previous), row["id"]),
                        )
                    counts[decision] += 1
            time.sleep(4)
    finally:
        client.close()
        db.close()
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pupphoto", type=Path, default=Path("../pupphoto"))
    with lock(ROOT / "transfer-review.lock"):
        recover(ap.parse_args().pupphoto)

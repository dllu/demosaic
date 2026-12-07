"""Plan and fetch an isolated train-only Commons cohort. Run from the repository root."""

import argparse
import collections
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from quarantine_commons_series import matching_rules, validate_policy

from demosaic.prepare import free_license, split_for

ROOT = Path("/mnt/external/corpus-v2")
SOURCE = Path("/mnt/external/qi")
GIB = 2**30
FIELDS = """page_id,sha1_hex,title,original_url,page_url,width,height,byte_size,mime_type,
image_timestamp,author,author_html,license,license_url,credit,attribution,extmetadata_json,
download_path,status"""
SCENES = re.compile(
    r"DSCF(?:3835|3842|3879|3880|3883|3689|5964)|Ochanomizu|"
    r"Guangzhou international finance cent(?:er|re)|Union Pacific celebration plaque",
    re.IGNORECASE,
)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextlib.contextmanager
def lock(path):
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def database(root):
    db = sqlite3.connect(root / "queue.sqlite3", timeout=60)
    db.row_factory = sqlite3.Row
    db.execute("pragma journal_mode=wal")
    return db


def factor(w, h):
    desired = 8 if w * h >= 36_000_000 else 6 if w * h >= 20_000_000 else 4
    return next((n for n in (8, 6, 4) if n <= desired and min(w, h) // n >= 512), None)


def priority(tier, author, rank):
    # Round-robin within a tier; a fixed author hash avoids preferring the most
    # prolific authors when only the first few hundred transfers have finished.
    author_order = int.from_bytes(hashlib.sha256(author.encode()).digest()[:4], "big") % 1_000_000
    band = min(tier, 2) if tier != 3 else 1
    return band * 10**12 + rank * 1_000_000 + author_order


def inventory():
    cfg = json.loads(Path("configs/ca-corpus.json").read_text())
    manifest = Path(cfg["manifest"])
    if sha(manifest) != cfg["manifest_sha256"]:
        raise ValueError("Unexpected live photo manifest")
    with manifest.open() as f:
        return {r["id"]: r for r in map(json.loads, f)}, cfg


def plan(root):
    manifest, cfg = inventory()
    rules = validate_policy(
        json.loads(Path("configs/commons-development-series-exclusions-20261017.json").read_text())
    )
    db = database(root)
    db.executescript("""
        create table if not exists jobs (
            id text primary key, metadata text not null, author text not null, tier int not null,
            factor int not null, position int not null, state text not null, bytes int not null,
            original text, error text, outcome text
        );
        create index if not exists next_job on jobs(state,position);
        create table if not exists settings (key text primary key, value text not null);
    """)
    if db.execute("select count(*) from settings").fetchone()[0]:
        raise ValueError("Queue is already initialized")
    source = sqlite3.connect(f"file:{SOURCE}/quality_images.sqlite3?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    sql = f"""select {FIELDS} from images where eligible=1 and in_category=1
        and status in ('downloaded','pending') and width*height between 12000000 and 120000000
        and (status='downloaded' or width*height>=36000000 or mime_type like '%tiff'
          or (width*height>=20000000 and image_timestamp>='2018')) order by sha1_hex,page_id"""
    counts = collections.Counter()
    ranks = collections.Counter()
    seen = set()
    # Full SHA ordering randomizes each author reproducibly within each tier.
    for r in source.execute(sql):
        row = dict(r)
        key = row["sha1_hex"]
        if not re.fullmatch("[0-9a-f]{40}", key or "") or key in seen:
            continue
        previous = manifest.get(key)
        local = row["status"] == "downloaded"
        if local and (not previous or previous["split"] != "train"):
            continue
        if not local and ((previous and previous["split"] != "train") or split_for(key) != "train"):
            continue
        if not free_license(row["license"]) or not row["author"] or not row["original_url"]:
            continue
        if SCENES.search(row["title"]) or matching_rules(row["title"], rules):
            continue
        fac = factor(row["width"], row["height"])
        if not fac or row["byte_size"] <= 0:
            continue
        tier = (
            0
            if "tiff" in row["mime_type"]
            else 1
            if row["width"] * row["height"] >= 36000000
            else 2
        )
        author = " ".join(row["author"].casefold().split())
        rank_key = (local, tier, author)
        position = priority(tier, author, ranks[rank_key])
        ranks[rank_key] += 1
        original = None
        if local:
            original = (SOURCE / row["download_path"]).resolve()
            if not original.is_relative_to(SOURCE) or not original.is_file():
                counts["local_original_missing"] += 1
                continue
            row["previous_cache"] = previous["cache"]
            row["previous_cache_sha256"] = previous["cache_sha256"]
        db.execute(
            "insert into jobs values (?,?,?,?,?,?,?,?,?,null,null)",
            (
                key,
                json.dumps(row, ensure_ascii=False),
                author,
                tier,
                fac,
                position,
                "local" if local else "pending",
                row["byte_size"],
                str(original) if original else None,
            ),
        )
        seen.add(key)
        counts["local" if local else "pending"] += 1
    source.close()
    db.execute(
        "insert into settings values ('plan',?)", (json.dumps({"manifest": cfg, "counts": counts}),)
    )
    db.commit()
    print(dict(counts), flush=True)


def fetch(root, pupphoto, reserve, buffer):
    sys.path.insert(0, str(pupphoto.resolve()))
    import download_quality_images as downloader

    db = database(root)
    if not db.execute("select 1 from settings where key='plan'").fetchone():
        raise ValueError("Plan is incomplete")
    with downloader.client_from_config(pupphoto / "config.toml", True).session as session:
        user_agent = session.headers["User-Agent"]
    pacer = downloader.RequestPacer(downloader.MAX_REQUESTS_PER_SECOND)
    downloader.install_signal_handlers()
    # Only this producer writes files in staging. Resume .part files after interruption.
    staging = root / "staging"
    staging.mkdir(exist_ok=True)
    # Remove our own verified staging files left between a durable terminal
    # database commit and unlink. Originals in the Commons archive are read-only.
    for path in staging.glob("images/*/*/*"):
        key = path.name.split(".")[0]
        state = db.execute("select state from jobs where id=?", (key,)).fetchone()
        if state and state[0] not in ("pending", "ready"):
            path.unlink(missing_ok=True)
    pending = {}
    inflight = set()
    fetched = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        while True:
            cached = db.execute(
                "select coalesce(sum(bytes),0) from jobs where state='ready'"
            ).fetchone()[0]
            scheduled_bytes = sum(pending.values())
            rows = db.execute(
                "select * from jobs where state='pending' order by position,id limit 6"
            ).fetchall()
            for r in rows:
                if r["id"] in inflight or len(pending) >= 3 or downloader.STOP_EVENT.is_set():
                    continue
                if (
                    cached + scheduled_bytes + r["bytes"] > buffer
                    or shutil.disk_usage(root).free < reserve + scheduled_bytes + r["bytes"]
                ):
                    break
                row = json.loads(r["metadata"])
                record = downloader.rows_to_download_records([row])[0]
                future = executor.submit(
                    downloader.download_one, staging, record, user_agent, pacer
                )
                pending[future] = r["bytes"]
                inflight.add(r["id"])
                future.key = r["id"]
                scheduled_bytes += r["bytes"]
            if not pending:
                if not rows or downloader.STOP_EVENT.is_set():
                    break
                time.sleep(5)
                continue
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                del pending[future]
                key = future.key
                inflight.remove(key)
                result = future.result()
                if result.ok:
                    db.execute(
                        "update jobs set state='ready',original=?,error=null where id=?",
                        (str(staging / result.relative_path), key),
                    )
                    fetched += 1
                elif not downloader.STOP_EVENT.is_set():
                    db.execute(
                        "update jobs set state='fetch_error',error=? where id=?",
                        (result.error, key),
                    )
                    # The next attempt can start cleanly. Failed partials must not fill staging.
                    record = downloader.rows_to_download_records(
                        [
                            json.loads(
                                db.execute(
                                    "select metadata from jobs where id=?", (key,)
                                ).fetchone()[0]
                            )
                        ]
                    )[0]
                    dest = downloader.destination_path(staging, record)
                    dest.with_name(dest.name + ".part").unlink(missing_ok=True)
                db.commit()
                if not result.ok or fetched % 100 == 0:
                    print(key, fetched, result.ok, result.error, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "fetch", "status"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--pupphoto", type=Path, default=Path("../pupphoto"))
    parser.add_argument("--reserve-gib", type=int, default=96)
    parser.add_argument("--buffer-gib", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    if root != ROOT and ROOT not in root.parents:
        parser.error("Use the isolated corpus-v2 root")
    if min(args.reserve_gib, args.buffer_gib) < 1:
        parser.error("Invalid disk budget")
    root.mkdir(exist_ok=True, parents=True)
    if args.action == "status":
        db = database(root)
        print(
            [
                tuple(r)
                for r in db.execute("select state,count(*),sum(bytes) from jobs group by state")
            ]
        )
        return
    with lock(root / (args.action + ".lock")):
        if args.action == "plan":
            plan(root)
        else:
            with lock(Path(".cache/commons-qi-download.lock")):
                fetch(root, args.pupphoto, args.reserve_gib * GIB, args.buffer_gib * GIB)


if __name__ == "__main__":
    main()

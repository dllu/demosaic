"""Discover licensed photographic originals in underrepresented Commons collections."""

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

from corpus_v2_queue import ROOT, SCENES, SOURCE, database, factor, lock, priority
from quarantine_commons_series import matching_rules, validate_policy

from demosaic.prepare import free_license, split_for


def categories():
    yield from [
        "Night markets in Taiwan",
        "Night markets in Thailand",
        "Night in Tokyo",
        "Night in Seoul",
        "Night in Hong Kong",
        "Street food in India",
        "Street food in Indonesia",
        "Street food in Vietnam",
        "Textiles of Mexico",
        "Weaving in India",
        "Weaving in Indonesia",
        "Theatre in Japan",
        "Music festivals in South Korea",
        "Railway stations in Japan",
        "Railway stations in India",
    ]
    for contest in ("Folklore", "Earth", "Monuments"):
        for year in (2025, 2024, 2023):
            for country in (
                "India",
                "Japan",
                "South Korea",
                "Taiwan",
                "Indonesia",
                "Thailand",
                "Vietnam",
                "Malaysia",
                "Philippines",
                "Brazil",
                "Mexico",
                "Nigeria",
                "Ghana",
                "Kenya",
                "South Africa",
            ):
                yield f"Images from Wiki Loves {contest} {year} in {country}"


def discover(pupphoto, target):
    sys.path.insert(0, str(pupphoto.resolve()))
    from download_quality_images import EXTMETADATA_FIELDS, client_from_config, record_from_page

    client = client_from_config(pupphoto / "config.toml", True)
    db = database(ROOT)
    source = sqlite3.connect(f"file:{SOURCE}/quality_images.sqlite3?mode=ro", uri=True)
    rules = validate_policy(
        json.loads(Path("configs/commons-development-series-exclusions-20261017.json").read_text())
    )
    db.executescript("""
        create table if not exists categories(category text primary key, cursor text,
            examined int not null, admitted int not null, finished int not null);
        create table if not exists category_sources(id text primary key, category text, author text);
        create index if not exists category_author on category_sources(category,author);
    """)
    total = db.execute("select count(*) from category_sources").fetchone()[0]
    topics = (
        "portrait",
        "concert",
        "textile",
        "festival",
        "night",
        "kitchen",
        "Japan",
        "Korea",
        "Philippines",
        "Guam",
        "Indonesia",
        "India",
        "Ghana",
        "Kenya",
        "Brazil",
    )
    government = [
        (f"DVIDS {topic}", f'insource:"dvidshub.net" {topic} filetype:bitmap') for topic in topics
    ]
    collections = [(name, f'incategory:"{name}" filetype:bitmap') for name in categories()]
    for category, search in government + collections:
        checkpoint = db.execute("select * from categories where category=?", (category,)).fetchone()
        if checkpoint and checkpoint["finished"]:
            continue
        cursor = json.loads(checkpoint["cursor"]) if checkpoint else {}
        seen = checkpoint["examined"] if checkpoint else 0
        added = checkpoint["admitted"] if checkpoint else 0
        while total < target:
            result = client.request(
                action="query",
                generator="search",
                gsrsearch=search,
                gsrnamespace=6,
                gsrlimit=50,
                prop="imageinfo",
                iiprop="url|size|mime|mediatype|sha1|timestamp|extmetadata",
                iiextmetadatalanguage="en",
                iiextmetadatafilter="|".join(EXTMETADATA_FIELDS),
                **cursor,
            )
            pages = result.get("query", {}).get("pages", [])
            seen += len(pages)
            for page in pages:
                row = record_from_page(page, 1)
                is_gov = category.startswith("DVIDS ")
                if is_gov:
                    metadata = json.dumps(row.get("extmetadata_json") or "").casefold()
                    if (
                        row["license"] != "Public domain"
                        or "dvidshub.net" not in metadata
                        or not re.search(
                            r"u\.?s\.? (?:army|navy|air force|marine|coast guard|department of defense)|united states (?:air force|army|navy|marine)",
                            metadata,
                        )
                        or re.search(
                            r"courtesy|contractor|third.party|all rights reserved", metadata
                        )
                    ):
                        continue
                key = row["sha1_hex"]
                if not row["eligible"] or not re.fullmatch("[a-f0-9]{40}", key or ""):
                    continue
                w, h = row["width"], row["height"]
                if not (
                    16_000_000 <= w * h <= 120_000_000
                    and row["image_timestamp"] >= "2016"
                    and row["byte_size"] > 0
                    and row["mime_type"] in ("image/jpeg", "image/tiff")
                    and free_license(row["license"])
                    and row["author"]
                    and split_for(key) == "train"
                ):
                    continue
                if SCENES.search(row["title"]) or matching_rules(row["title"], rules):
                    continue
                # An older QI decision (including quarantine) takes precedence across providers.
                if source.execute(
                    "select 1 from images where sha1_hex=? limit 1", (key,)
                ).fetchone():
                    continue
                fac = factor(w, h)
                if not fac:
                    continue
                author = " ".join(row["author"].casefold().split())
                n = db.execute(
                    "select count(*) from category_sources where category=? and author=?",
                    (category, author),
                ).fetchone()[0]
                if n >= 16:
                    continue
                row.update(
                    source_pool="US government on Commons" if is_gov else "Commons category",
                    category=category,
                )
                updated = db.execute(
                    "insert or ignore into jobs values (?,?,?,?,?,?,?,?,null,null,null)",
                    (
                        key,
                        json.dumps(row, ensure_ascii=False),
                        author,
                        3,
                        fac,
                        priority(3, author, n),
                        "pending",
                        row["byte_size"],
                    ),
                )
                if updated.rowcount:
                    db.execute(
                        "insert into category_sources values (?,?,?)", (key, category, author)
                    )
                    added += 1
                    total += 1
                if total >= target:
                    break
            cursor = result.get("continue", {})
            finished = not cursor or seen >= 800 or added >= 140
            db.execute(
                "insert or replace into categories values (?,?,?,?,?)",
                (category, json.dumps(cursor), seen, added, int(finished)),
            )
            db.commit()
            if finished or total >= target:
                print(category, seen, added, total, flush=True)
            time.sleep(4)
            if finished:
                break
        if total >= target:
            break
    client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pupphoto", type=Path, default=Path("../pupphoto"))
    parser.add_argument("--target", type=int, default=15000)
    args = parser.parse_args()
    with lock(ROOT / "categories.lock"):
        discover(args.pupphoto, args.target)

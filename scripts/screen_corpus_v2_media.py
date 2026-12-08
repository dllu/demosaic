"""Check current Commons rights, file identity and subject categories before publication."""

import argparse
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from corpus_v2_freeze import attribution_agrees, license_agrees
from corpus_v2_queue import ROOT, SCENES, database, lock, sha
from quarantine_commons_series import matching_rules, validate_policy

FILTERS = (
    (
        "reproduction of a two-dimensional work",
        re.compile(
            r"^(artworks (digital representation of|main subject) 2d work|photographs of paintings\b|"
            r"(?:oil |watercolou?r )?paintings (?:by|in|of|from)\b|(?:postage |revenue )?stamps (?:of|from)\b)|"
            r"\bon (?:postage )?stamps$",
            re.IGNORECASE,
        ),
    ),
    (
        "night-vision or infrared rendering",
        re.compile(
            r"^(?:night[- ]vision|infrared|thermal) (?:images|photograph(?:s|y))\b", re.IGNORECASE
        ),
    ),
    (
        "synthetic source",
        re.compile(
            r"^(?:ai[- ]generated|computer[- ]generated|3d[- ]rendered) (?:images|art|photographs)|"
            r"^images generated (?:by|with) (?:stable diffusion|midjourney|dall.e)",
            re.IGNORECASE,
        ),
    ),
    (
        "pending Commons rights review",
        re.compile(
            r"(?:license review needed|images? (?:with|from) .*\(review needed\)|"
            r"copyright violations|files with no permission|possibly unfree)",
            re.IGNORECASE,
        ),
    ),
    (
        "archival print, illustrated cover or map",
        re.compile(
            r"^(?:ukiyo-e (?:of|by)|(?:\d{4}s? )?(?:woodcuts|woodblock prints|lithographs|"
            r"etchings|engravings) (?:of|in|from|by)|(?:actor |warrior |fine )?prints (?:by|from|in)|"
            r"print series by|album d['’]estampes|kabuki scenes by utagawa|hashira-e by|"
            r"(?:\d{4} )?magazine covers(?:$| (?:of|from|by))|(?:geological|topographic) maps of)\b",
            re.IGNORECASE,
        ),
    ),
)


def subject_decision(categories, title):
    for reason, pattern in FILTERS:
        if any(pattern.search(category) for category in categories):
            return reason
    if "Kabuki in art" in categories and re.search(r"\bestampe\b", title, re.IGNORECASE):
        return "archival print, illustrated cover or map"
    if any(re.match(r"Album met .*foto", c, re.IGNORECASE) for c in categories) and any(
        re.search(r"\bin the (?:17|18)\d{2}s?\b", c, re.IGNORECASE) for c in categories
    ):
        return "scanned historical photographic album"
    if "Images from the Library of Congress" in categories and any(
        re.match(r"PD-old-\d+(?:-expired)?$", c, re.IGNORECASE) for c in categories
    ):
        return "historical Library of Congress reproduction"
    return "eligible"


def decision(previous, record, categories, rules):
    if record is None:
        return "unavailable Commons file"
    if any(
        previous.get(k) != record.get(k)
        for k in ("page_id", "sha1_hex", "byte_size", "width", "height", "mime_type")
    ):
        return "current original differs"
    return after_identity(previous, record, categories, rules)


def after_identity(previous, record, categories, rules):
    if not license_agrees(record) or not attribution_agrees(previous, record):
        return "rights or attribution changed"
    if SCENES.search(record["title"]) or matching_rules(record["title"], rules):
        return "reserved series"
    return subject_decision(categories, record["title"])


def run(pupphoto):
    sys.path.insert(0, str(pupphoto.resolve()))
    from download_quality_images import EXTMETADATA_FIELDS, client_from_config, record_from_page

    policy = Path("configs/commons-development-series-exclusions-20261017.json")
    rules = validate_policy(json.loads(policy.read_text()))
    recipe = json.dumps(
        {
            "code_sha256": sha(__file__),
            "policy_sha256": sha(policy),
            "attribution_code_sha256": sha(attribution_agrees.__code__.co_filename),
        },
        sort_keys=True,
    )
    db = database(ROOT)
    db.execute("""create table if not exists media_review (id text primary key, utc text not null,
        categories text not null, page_evidence text not null, decision text not null)""")
    old = db.execute("select value from settings where key='media'").fetchone()
    if old and old[0] != recipe:
        raise ValueError("Media review recipe changed")
    db.execute("insert or ignore into settings values ('media',?)", (recipe,))
    db.commit()
    client = client_from_config(pupphoto / "config.toml", True)
    try:
        while True:
            rows = db.execute("""select jobs.id,jobs.metadata from jobs where state='prepared'
                and not exists (select 1 from media_review where media_review.id=jobs.id)
                order by id limit 50""").fetchall()
            if (
                len(rows) < 50
                and db.execute(
                    "select 1 from jobs where state in ('pending','local','ready') limit 1"
                ).fetchone()
            ):
                time.sleep(15)
                continue
            if not rows:
                break
            sources = [json.loads(r["metadata"]) for r in rows]
            response = client.request(
                action="query",
                pageids="|".join(str(m["page_id"]) for m in sources),
                prop="imageinfo",
                iiprop="size|url|mime|mediatype|sha1|timestamp|extmetadata",
                iiextmetadatalanguage="en",
                iiextmetadatafilter="|".join([*EXTMETADATA_FIELDS, "Categories"]),
            )
            pages = {
                p["pageid"]: p
                for p in response.get("query", {}).get("pages", [])
                if "pageid" in p and p.get("imageinfo")
            }
            reasons = {}
            with db:
                for source in sources:
                    page = pages.get(source["page_id"])
                    record = record_from_page(page, 0) if page else None
                    tags = (
                        page["imageinfo"][0]
                        .get("extmetadata", {})
                        .get("Categories", {})
                        .get("value", "")
                        .split("|")
                        if page
                        else []
                    )
                    result = decision(source, record, tags, rules)
                    evidence = (
                        {
                            k: record.get(k)
                            for k in (
                                "page_id",
                                "title",
                                "page_url",
                                "sha1_hex",
                                "image_timestamp",
                                "author",
                                "attribution",
                                "credit",
                                "license",
                                "license_url",
                            )
                        }
                        if record
                        else {}
                    )
                    db.execute(
                        "insert into media_review values (?,?,?,?,?)",
                        (
                            source["sha1_hex"],
                            datetime.now(UTC).isoformat(),
                            json.dumps(tags, ensure_ascii=False),
                            json.dumps(evidence, ensure_ascii=False),
                            result,
                        ),
                    )
                    reasons[result] = reasons.get(result, 0) + 1
            print(json.dumps(reasons), flush=True)
            time.sleep(4)
    finally:
        client.close()
        db.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pupphoto", type=Path, default=Path("../pupphoto"))
    with lock(ROOT / "media.lock"):
        run(ap.parse_args().pupphoto)

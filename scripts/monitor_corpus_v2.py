"""Write local progress, throughput and completion evidence without touching the trainer."""

import argparse
import collections
import json
import shutil
import sqlite3
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("/mnt/external/corpus-v2")


def units():
    proc = subprocess.run(
        [
            "systemctl",
            "--user",
            "show",
            "demosaic-corpus-v2-*.service",
            "-p",
            "Id",
            "-p",
            "ActiveState",
            "-p",
            "SubState",
            "-p",
            "NRestarts",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = {}
    for section in proc.stdout.strip().split("\n\n"):
        fields = dict(line.split("=", 1) for line in section.splitlines() if "=" in line)
        if "Id" in fields:
            result[fields.pop("Id")] = fields
    return result


def status():
    with sqlite3.connect(f"file:{ROOT}/queue.sqlite3?mode=ro", uri=True, timeout=30) as db:
        db.execute("begin")
        states = dict(db.execute("select state,count(*) from jobs group by state"))
        embedded, held = db.execute(
            "select count(*),coalesce(sum(withheld),0) from content"
        ).fetchone()
        fetched, bytes_fetched = db.execute(
            "select count(*),coalesce(sum(bytes),0) from jobs where original like ?",
            (str(ROOT / "staging") + "/%",),
        ).fetchone()
        categories = db.execute("select count(*) from category_sources").fetchone()[0]
        categories_done = db.execute("select count(*) from categories where finished=1").fetchone()[
            0
        ]
        has_media = db.execute(
            "select 1 from sqlite_master where type='table' and name='media_review'"
        ).fetchone()
        media = (
            dict(db.execute("select decision,count(*) from media_review group by decision"))
            if has_media
            else {}
        )
    native = collections.Counter()
    native_counts = {}
    for loc in ("outcomes", "owner"):
        count = 0
        for f in (ROOT / "raw" / loc).glob("*.json"):
            if f.name != "selection.json":
                native[json.loads(f.read_text())["status"]] += 1
                count += 1
        native_counts[loc] = count
    raw = ROOT / "raw"
    public = (
        json.loads((raw / "selection.json").read_text())
        if (raw / "selection.json").is_file()
        else {}
    )
    private = (
        json.loads((raw / "owner/selection.json").read_text())
        if (raw / "owner/selection.json").is_file()
        else None
    )
    active = units()
    for state in ("pending", "local", "ready"):
        states.setdefault(state, 0)
    deficits = []
    for role, need in (
        ("fetch", states["pending"]),
        ("prepare", sum(states[n] for n in ("ready", "local"))),
        ("content", states.get("prepared", 0) - embedded),
        ("media", states.get("prepared", 0) - sum(media.values())),
    ):
        unit = active.get(f"demosaic-corpus-v2-{role}.service")
        if need and (not unit or unit["ActiveState"] not in ("active", "activating")):
            deficits.append(f"{role}: {need} remaining without active unit")
        elif need and unit and unit["SubState"] == "auto-restart":
            deficits.append(f"{role}: {unit['NRestarts']} restarts, last invocation exited")
    done = (
        not deficits
        and not any(states[k] for k in ("pending", "local", "ready"))
        and embedded == states.get("prepared", 0)
        and sum(media.values()) == embedded
    )
    return {
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "unix_time": time.time(),
        "states": states,
        "verified_remote_originals": fetched,
        "verified_remote_bytes": bytes_fetched,
        "semantic_screened": embedded,
        "semantic_withheld": held,
        "commons_media_reviews": media,
        "targeted_category_candidates": categories,
        "searches_finished": categories_done,
        "native_outcomes": dict(native),
        "raw_completion": {
            "public_and_prior_expected": len(public.get("approved", []))
            + len(public.get("new", [])),
            "public_and_prior_observed": native_counts["outcomes"],
            "additional_private_expected": len(private) if private is not None else None,
            "additional_private_observed": native_counts["owner"],
            "visual_review_boards": (raw / "content-review-v1/receipt.json").is_file(),
            "published": (raw / "release-v1/receipt.json").is_file(),
        },
        "free_gib": round(shutil.disk_usage(ROOT).free / 2**30, 2),
        "units": active,
        "problems": deficits,
        "photo_queue_drained": done,
    }


def watch():
    log = ROOT / "progress.jsonl"
    # At two-minute intervals a little over an hour of history is sufficient.
    history = collections.deque(maxlen=32)
    cutoff = time.time() - 3720
    if log.exists():
        with log.open() as f:
            for line in f:
                try:
                    recorded = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if recorded["unix_time"] >= cutoff:
                    history.append((recorded["unix_time"], recorded["verified_remote_originals"]))
    while True:
        row = status()
        now, fetched = row["unix_time"], row["verified_remote_originals"]
        history.append((now, fetched))
        while len(history) > 1 and history[1][0] <= now - 3600:
            history.popleft()
        start, previous = history[0]
        minutes = (now - start) / 60
        row["rate_window_minutes"] = round(minutes, 1)
        if minutes >= 10:
            rate = (fetched - previous) / (now - start)
            row["observed_fetches_per_second"] = round(rate, 3)
            if rate > 0:
                row["estimated_remaining_fetch_hours_at_observed_rate"] = round(
                    row["states"]["pending"] / (rate * 3600), 1
                )
        tmp = ROOT / "status.json.tmp"
        tmp.write_text(json.dumps(row, indent=2) + "\n")
        tmp.replace(ROOT / "status.json")
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if (
            row["photo_queue_drained"]
            and row["raw_completion"]["published"]
            and (ROOT / "completion.json").is_file()
        ):
            break
        time.sleep(120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true")
    if ap.parse_args().watch:
        watch()
    else:
        print(json.dumps(status(), indent=2))

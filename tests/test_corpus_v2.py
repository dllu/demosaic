import json
import sqlite3

import corpus_v2_categories
import numpy as np
import pytest
from corpus_v2_freeze import (
    attribution_agrees,
    current_source,
    license_agrees,
    probabilities,
    train_unique,
)
from corpus_v2_holdouts import Holdouts, hashes
from corpus_v2_prepare import bands, classify, scalar
from corpus_v2_queue import factor, priority, sha
from corpus_v2_sampling import CorpusPhotos
from correct_corpus_v2_dng import crop_bounds
from PIL import Image, TiffImagePlugin
from retry_corpus_v2_downloads import eligible
from screen_corpus_v2_media import decision, subject_decision


def test_dng_crop_uses_active_area_and_preserves_the_cfa_lattice():
    q2 = {
        "ActiveArea": "0 0 5632 8392",
        "DefaultCropOrigin": "12 24",
        "DefaultCropSize": "8368 5584",
    }
    assert crop_bounds(q2, [0, 0, 5632, 8392], [5632, 8424]) == [12, 24, 8368, 5584]
    shifted = {
        "ActiveArea": "4 8 604 808",
        "DefaultCropOrigin": "11 13",
        "DefaultCropSize": "700 500",
    }
    assert crop_bounds(shifted, [8, 12, 596, 796], [610, 815]) == [8, 12, 696, 496]
    assert crop_bounds({}, [0, 0, 400, 400], [400, 400]) is None
    with pytest.raises(ValueError, match="contradicts"):
        crop_bounds(dict(q2, DefaultCropSize="9999 5584"), [0, 0, 5632, 8392], [5632, 8424])


def test_child_collections_are_bound_across_restarts(monkeypatch):
    db = sqlite3.connect(":memory:")
    db.execute("create table category_branches(parent text primary key, depth int, children text)")
    monkeypatch.setattr(corpus_v2_categories.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        corpus_v2_categories, "categories", lambda: iter(["Night markets in Taiwan"])
    )

    class API:
        def request(self, **args):
            names = {
                "Category:Night markets in Taiwan": ["Shilin Night Market", "DSCF3879"],
                "Category:Shilin Night Market": ["Food at Shilin Night Market"],
            }.get(args["cmtitle"], [])
            return {
                "query": {"categorymembers": [{"title": "Category:" + n, "ns": 14} for n in names]}
            }

    first = list(corpus_v2_categories.searches(API(), db, [], []))
    assert (
        "Food at Shilin Night Market",
        'incategory:"Food at Shilin Night Market" filetype:bitmap',
    ) in first
    assert not any("DSCF3879" in s for s, _ in first)
    assert first == list(corpus_v2_categories.searches(None, db, [], []))


def test_civilian_government_credits_and_institutional_grants():
    photo = {
        "title": "File:Field crew at work.jpg",
        "license": "Public domain",
        "author": "NASA/Jane Example",
        "credit_html": '<a href="https://images.nasa.gov/details/field">Source</a>',
    }
    eligible = corpus_v2_categories.agency_source
    assert eligible(photo, "NASA")
    for changes in [
        {"author": "Contractor working for NASA"},
        {"author": "NASA/JPL-Caltech"},
        {"author": "Contributor"},
        {"license": "CC BY 4.0"},
        {"title": "File:Artist’s concept.jpg"},
        {"credit_html": "https://nasa.gov.example.com/x"},
        {"credit_html": "https://[broken"},
    ]:
        assert not eligible(dict(photo, **changes), "NASA")
    smithsonian = dict(
        photo, author="Smithsonian Institution", credit_html="https://www.si.edu/object/test"
    )
    assert not eligible(smithsonian, "Smithsonian")
    assert eligible(dict(smithsonian, license="CC0"), "Smithsonian")


def test_distinguish_archive_prints_from_live_photography():
    for category in (
        "Ukiyo-e of Koi Nyōbō Somewake Tazuna",
        "Woodblock prints of Japan in a museum",
        "Album d'estampes de kabuki",
        "1875 woodcuts of Japan",
        "1935 magazine covers",
        "Geological maps of Puerto Rico",
    ):
        assert (
            subject_decision([category], "File:Example.jpg")
            == "archival print, illustrated cover or map"
        )
    assert subject_decision(["Kabuki in art"], "File:Scène de kabuki - estampe.jpg").startswith(
        "archival print"
    )
    assert subject_decision(
        ["Kyoto in the 1890s", "Album met 69 foto's"], "File:Old street.tif"
    ).startswith("scanned historical")
    assert (
        subject_decision(
            ["Kabuki actors", "Woodcut artists", "Geology of Puerto Rico"], "File:Rehearsal.jpg"
        )
        == "eligible"
    )


def test_historical_loc_item_and_current_concert_have_separate_decisions():
    cats = ["Images from the Library of Congress", "Concerts in Berlin"]
    assert subject_decision(cats, "File:Concert.jpg") == "eligible"
    assert (
        subject_decision([*cats, "PD-old-70-expired"], "File:Concert.tif")
        == "historical Library of Congress reproduction"
    )


def test_missing_exif_gps_rationals_are_valid_json():
    value = (TiffImagePlugin.IFDRational(0, 0), float("inf"), TiffImagePlugin.IFDRational(3, 2))
    assert json.dumps(scalar(value), allow_nan=False) == "[null, null, 1.5]"


def test_transfer_reconciliation_preserves_frozen_source_and_rights():
    row = {
        "page_id": 123,
        "sha1_hex": "a" * 40,
        "byte_size": 10000,
        "width": 2000,
        "height": 1000,
        "author": "Author",
        "title": "File:Portrait.jpg",
        "eligible": 1,
        "mime_type": "image/jpeg",
        "original_url": "https://upload.wikimedia.org/wikipedia/commons/a/b/source.jpg",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
    }
    assert eligible(row, dict(row, title="File:New title.jpg"), []) == "requeued"
    assert eligible(row, dict(row, title="File:DSCF3879.jpg"), []) == "reserved series"
    for key in ("sha1_hex", "license", "credit", "author", "width", "page_id"):
        assert (
            eligible(row, dict(row, **{key: "changed"}), [])
            == "identity, attribution or rights changed"
        )
    for categories, expected in [
        (["Night in Tokyo", "Street photography"], "eligible"),
        (["Night vision photographs of people"], "night-vision or infrared rendering"),
        (["Paintings in Ireland"], "reproduction of a two-dimensional work"),
        (["Photographs of paintings by A"], "reproduction of a two-dimensional work"),
        (["Images from Unsplash (review needed)"], "pending Commons rights review"),
    ]:
        assert decision(row, row, categories, []) == expected
    assert decision(row, dict(row, sha1_hex="different"), [], []) == "current original differs"


def test_current_author_text_preserves_the_grant_and_exported_attribution():
    previous = {
        "page_id": 5,
        "sha1_hex": "a" * 40,
        "title": "File:Older.jpg",
        "page_url": "old",
        "author": "Photographer A: if applicable terms of the licenses listed here not appropriate.",
        "license": "CC BY-SA 3.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/3.0",
        "attribution": "A",
        "credit": "Own work",
    }
    live = dict(
        previous,
        title="File:Renamed.jpg",
        page_url="new",
        author=previous["author"].replace("here not", "here are not"),
    )
    assert attribution_agrees(previous, live)
    revised = current_source(previous, live)
    assert revised["author"] == live["author"] and revised["page_url"] == "new"
    assert attribution_agrees(
        dict(previous, author="A (CC-BY-SA-3.0)"), dict(live, author="A (CC BY-SA 3.0)")
    )
    for changes in (
        {"author": live["author"].replace("A:", "B:")},
        {"credit": "Other"},
        {"attribution": "Unknown"},
        {"license": "CC BY 3.0"},
        {"author": live["author"] + " Noncommercial."},
    ):
        assert not attribution_agrees(previous, dict(live, **changes))
    with pytest.raises(ValueError, match="does not match"):
        current_source(previous, dict(live, sha1_hex="b" * 40))


def test_adaptive_factor_preserves_native_patch_size():
    assert factor(9000, 6000) == 8
    assert factor(12000, 3000) == 4
    assert factor(6000, 4000) == 6
    assert factor(20000, 1900) is None
    assert priority(1, "one", 0) < priority(1, "two", 1) < priority(2, "one", 0)


def test_area_average_is_in_linear_light():
    pixels = np.zeros((4, 4, 3), np.uint8)
    pixels[:2] = 255
    target = bands(Image.fromarray(pixels), 4)
    assert target.shape == (1, 1, 3)
    assert np.all(target == 32768)


def test_partially_changed_perceptual_hash_and_rotation(tmp_path):
    thumb = np.random.default_rng(17).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    path = tmp_path / "refs.json"
    path.write_text(
        json.dumps(
            {
                "photos": [
                    {
                        "id": "hold",
                        "hashes": hashes(thumb),
                        "author": "a",
                        "date": "",
                        "title": "File:Scene.jpg",
                    }
                ]
            }
        )
    )
    assert Holdouts(path).match(np.rot90(thumb)[:, ::-1]) == ("hold", 0)
    # Every block differs. Querying only exact blocks would miss this neighbour.
    close = sum(1 << (16 * k) for k in range(4))
    rows = [
        {"id": str(x), "_out": {"hashes": [a, b]}} for x, a, b in [(1, 0, 1), (2, close, 2**64 - 1)]
    ]
    keep, dups = train_unique(rows)
    assert len(keep) == 1 and dups == [("2", "1")]


def test_author_cap_after_quality_and_cluster_weights():
    authors = ["prolific"] * 300 + [f"a-{i}" for i in range(230)]
    p, *_, cap = probabilities(
        authors, np.ones(len(authors)), np.arange(len(authors)) % 8, ["Commons QI"] * len(authors)
    )
    assert p[:300].sum() == pytest.approx(cap)
    assert p.sum() == pytest.approx(1)
    assert p.min() > 0


def test_rights_mismatch_and_iso_requires_residual_noise():
    assert not license_agrees(
        {"license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by-nc/4.0/"}
    )
    assert license_agrees(
        {
            "license": "CC BY-SA 3.0 de",
            "license_url": "https://creativecommons.org/licenses/by-sa/3.0/de/",
        }
    )
    m = {
        "chroma_p95": 0.5,
        "white": 0.0,
        "black": 0.0,
        "sharpness_p90": 0.01,
        "noise_y": 0.0,
        "noise_c": 0.0,
        "binned_noise_y": 0.001,
        "binned_noise_c": 0.001,
        "edge_count": 0,
    }
    exif = {"iso": 3200, "software": "Camera"}
    assert classify(m, exif, 0.5, True) == ([], ["high ISO"])
    m["binned_noise_y"] = 0.012
    assert classify(m, exif, 0.5, True) == ([], ["high ISO"])
    m["noise_y"] = 0.018
    assert classify(m, exif, 0.5, True)[0] == ["high ISO with residual binned noise"]


def test_sampler_replays_and_checks_cache_integrity(tmp_path):
    image = np.arange(16 * 16 * 3, dtype=np.uint16).reshape(16, 16, 3)
    cache = tmp_path / "image.npy"
    np.save(cache, image)
    row = {
        "id": "id",
        "cache": cache.name,
        "cache_sha256": sha(cache),
        "sampling_probability": 1,
        "shape": list(image.shape),
        "split": "train",
        "dtype": "uint16",
        "color_space": "linear-sRGB",
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    (tmp_path / "receipt.json").write_text(
        json.dumps({"photos": 1, "files": {"manifest.jsonl": sha(manifest)}})
    )
    sampler = CorpusPhotos(tmp_path, 42)
    _, first = sampler.patch(42, 8)
    sampler.patch(1, 8)
    assert np.array_equal(first, CorpusPhotos(tmp_path, 42).patch(42, 8)[1])
    np.save(cache, image + 1)
    with pytest.raises(ValueError, match="Changed target"):
        sampler.patch(42, 8)


def test_redraw_preserves_eligible_samples_and_checks_replacements(tmp_path):
    rows = []
    for i, size in enumerate((6, 12, 15)):
        cache = tmp_path / f"{i}.npy"
        image = np.arange(size * size * 3, dtype=np.uint16).reshape(size, size, 3)
        np.save(cache, image)
        rows.append(
            {
                "id": str(i),
                "cache": cache.name,
                "cache_sha256": sha(cache),
                "shape": list(image.shape),
                "sampling_probability": (0.5, 0.1, 0.4)[i],
                "split": "train",
                "dtype": "uint16",
                "color_space": "linear-sRGB",
            }
        )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "receipt.json").write_text(
        json.dumps({"photos": 3, "files": {"manifest.jsonl": sha(manifest)}})
    )
    sampler = CorpusPhotos(tmp_path, seed=91)
    replay = CorpusPhotos(tmp_path, seed=91)
    found = set()
    for pos in range(40):
        rng = np.random.default_rng(np.random.SeedSequence([91, pos]))
        small = rng.random() < 0.5
        key, patch = sampler.patch(pos, 8, redraw_small=True)
        if small:
            with pytest.raises(ValueError, match="cannot supply"):
                sampler.patch(pos, 8)
            assert key == ("1" if rng.random() < 0.2 else "2")
            found.add(key)
            again = replay.patch(pos, 8, redraw_small=True)
        else:
            again = sampler.patch(pos, 8)
        assert key == again[0] and np.array_equal(patch, again[1])
    assert found == {"1", "2"}
    assert sampler.patch(1, 14, redraw_small=True)[0] == "2"
    with pytest.raises(ValueError, match="No training photograph"):
        sampler.patch(1, 16, redraw_small=True)
    (tmp_path / "2.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Changed target"):
        sampler.patch(1, 14, redraw_small=True)

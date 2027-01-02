"""Source-bound research recipes. The earlier automatic Synthesis trial remains reproducible."""

import hashlib
import json
from pathlib import Path

from benchmark_sensor_backbones import digest
from nafnet_continuation_data import read

from demosaic.release_models import MODES


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def common_factors(rows):
    """Small practical indifference bands for exploration, not release acceptance."""
    base = rows["general28"]
    options = []
    for name in ("noise28", "flat28"):
        v = rows.get(name)
        if not v:
            continue
        flat = min(1 - v[k] / base[k] for k in ("green", "chroma"))
        gain = v["repeat"] - base["repeat"]
        photos = [v[k] - base[k] for k in ("shadows", "iso12800")]
        if (
            min(photos) >= -0.005
            and gain >= -0.03
            and flat >= -0.03
            and (flat >= 0.05 or gain >= 0.05 or sum(photos) >= 0.01)
        ):
            options.append((flat + gain, name))
    star = rows["profile28"]
    return {
        "noise": max(options)[1] if options else None,
        "profile": star["peak"] <= base["peak"] - 0.003
        and star["width"] <= min(3.0, base["width"] + 0.15)
        and star["spread"] <= base["spread"] + 0.01,
    }


def build_plan(cfg, stage, choice):
    from nafnet_detail_data import stage_plan

    if stage not in cfg["recovery_trials"] or choice["depth"] not in (30, 36):
        raise ValueError("Invalid recovery stage or depth")
    plan = stage_plan(cfg, "encoder30")
    if choice["depth"] == 36:
        plan["student_blocks"][4] = list(range(12))
    plan["photo_teacher_floor"] = cfg["anchor28"]["photo_teacher_floor"]
    plan["lr_peak"] = choice["rate"]
    if plan["lr_peak"] not in (0.00003, 0.00006) or choice["noise"] not in (
        None,
        "noise28",
        "flat28",
    ):
        raise ValueError("Unexpected recovery factor")
    if choice["noise"]:
        plan["balanced_repeat_fraction"] = cfg["noise28"]["balanced_repeat_fraction"]
    if choice["noise"] == "flat28":
        plan["flat_highpass_weight"] = cfg["flat28"]["flat_highpass_weight"]
    if choice["profile"]:
        plan["normal_profile_weight"] = cfg["profile28"]["normal_profile_weight"]
    for factor in ("dualguide", "phaseguide", "attend"):
        if factor in choice["extras"]:
            plan.update(cfg[factor])
    if not set(choice["extras"]) <= {"dualguide", "phaseguide", "attend"}:
        raise ValueError("Unknown recovery extra")
    plan.update(cfg[stage])
    if "dual_weight" in plan:
        plan["quality_sha256"] = MODES["quality"].sha256
    if stage in ("starfit", "fp8fit"):
        plan.update(
            steps=3000,
            snapshot_every=750,
            warmup=100,
            decay_start=1800,
            teacher_fade=[1000, 2000],
            patch_schedule=[[2500, 256], [3000, 320]],
            lr_peak=0.00002 if stage == "starfit" else 0.000008,
            warm_parent=choice["warm_parent"],
        )
        if stage == "starfit":
            plan["mosaic_weight"] = 0.0
        else:
            if choice["depth"] != 36 or len(choice["input_peaks"]) != 88:
                raise ValueError("Missing FP8 calibration")
            plan["input_peaks"] = choice["input_peaks"]
    return plan


def resolved_plan(config, stage, directory):
    path = directory / f"{stage}.json"
    decision = read(path)
    if (
        decision["stage"] != stage
        or not decision["run"]
        or decision["config_sha256"] != fingerprint(config)
        or decision["recipe_source_sha256"] != digest(Path(__file__))
    ):
        raise ValueError("Unmatched recovery recipe")
    return {**build_plan(config, stage, decision["choice"]), "selection_sha256": digest(path)}


def ranking(row):
    # Express all changes in dB. Resist trading a small camera panel against
    # most of the photo performance. Timing and artifact checks are separate.
    return (
        row["photo"]
        + row["ordinary"]
        + 0.2 * (row["iso12800"] + row["shadows"])
        + 0.1 * (row["known"] + row["unseen"])
        + 0.05 * row["repeat"]
    )


def choose_depth(candidates):
    """Prefer sub-30 s configurations. Retain the best research path if none qualifies."""
    fast = [k for k, v in candidates.items() if v["fast"]]
    return max(fast or candidates, key=lambda k: ranking(candidates[k]))


def accept_change(stage, new, old):
    if (old["fast"] and not new["fast"]) or any(
        new[k] < old[k] - limit
        for k, limit in (
            ("photo", 0.01),
            ("ordinary", 0.01),
            ("known", 0.08),
            ("unseen", 0.08),
            ("iso12800", 0.01),
            ("shadows", 0.01),
            ("repeat", 0.05),
        )
    ):
        return False
    if new["peak"] > old["peak"] + 0.005 or new["spread"] > old["spread"] + 0.015:
        return False
    if new["leakage"] > 1.1 * old["leakage"] or new["mesh"] < old["mesh"] - 0.01:
        return False
    if stage == "phaseguide":
        return (
            new["left"] >= old["left"] + 0.005
            and new["mesh"] >= old["mesh"]
            and new["intact"] >= old["intact"]
            and new["leakage"] <= old["leakage"] * 1.03
        )
    if stage in ("dualguide", "attend"):
        return (
            new["repeat"] > old["repeat"] + 0.03
            or new["iso12800"] + new["shadows"] > old["iso12800"] + old["shadows"] + 0.01
            or max(new[k] / old[k] for k in ("green", "chroma")) < 0.95
        )
    return ranking(new) > ranking(old)


def extendable(final, early):
    return (
        final["fast"]
        and final["photo"] > early["photo"] + 0.005
        and final["ordinary"] > early["ordinary"]
        and all(final[k] >= early[k] - 0.03 for k in ("known", "unseen", "repeat"))
    )

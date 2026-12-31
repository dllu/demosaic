"""Select a single exploratory combination from completed matched 12k panels."""

from statistics import mean

from benchmark_sensor_backbones import digest
from bind_native_backbone_endpoint import copy_verified, publish
from nafnet_continuation_data import read
from run_nafnet_continuation import label


def measures(ck, curve, root):
    """Bind each objective to this EMA. Camera references supply no pixelwise losses."""
    path = root / label(ck)
    sha = digest(ck)
    sources = {"paired_curve": digest(curve)}
    paired = read(curve)["rows"][label(ck)]
    if paired["checkpoint"] != sha or paired["observations_sha256"] != digest(
        path / "primary-rows.jsonl.gz"
    ):
        raise ValueError("Unmatched photo panel")

    def panel(name):
        file = path / (name + ".json")
        sources[name] = digest(file)
        return read(file)

    flat = panel("flat-nulls")
    noise = panel("confirm-snr")
    leakage = panel("crossing-leakage")
    star = panel("calibrated-plaque")
    cab = panel("cab-contrast")
    if (
        flat["checkpoints"][ck.stem] != sha
        or flat["count"] != 96
        or noise["checkpoint_sha256"] != sha
        or noise["sources"] != 512
        or leakage["sources"][ck.stem] != sha
        or star["checkpoint"] != sha
        or len(star["linear_edges"]) != 5
        or len(cab["cases"]) != 4
    ):
        raise ValueError("Missing or mismatched detail panel")
    mesh = {}
    for key, case in cab["cases"].items():
        model = case["models"][label(ck)]
        if model["checkpoint"] != sha or len(model["metrics"]) != 2:
            raise ValueError("Unmatched cab contrast")
        mesh[key] = [m["coherent_relative_contrast"] for m in model["metrics"]]
    errors = flat["summary"][ck.stem]["all"]
    return {
        "checkpoint": sha,
        "sources": sources,
        **paired["means"],
        "shadows": paired["photo_conditions"]["shadows"],
        "iso12800": paired["photo_conditions"]["iso12800-prior"],
        "repeat": noise["summary"]["high"]["repeat_snr_db"]["candidate_mean"],
        "green": errors["green_highpass_rms_dn16"]["mean"],
        "chroma": errors["chroma_highpass_rms_dn16"]["mean"],
        "left": min(mesh["cab/iso6400/fine-green-mesh-left"]),
        "mesh": mean(mean(pair) for pair in mesh.values()),
        "leakage": leakage["summary"][ck.stem]["outside-48-96"]["counterfactual_rms_dn16"]["mean"],
        "peak": max(
            v[1]
            for row in star["linear_edges"].values()
            for edge in row
            for v in edge["undershoot_overshoot_reversal"]
        ),
        "width": star["width_px"],
        "spread": star["midpoint_spread_px"],
    }


def choose(rows):
    """Rank only the trained student recipes. A fast teacher engine is a separate result."""
    base = rows["general28"]
    factors = []
    for name in ("gentle28", "encoder30", "anchor28"):
        if name not in rows:
            continue
        trial = rows[name]
        if trial["ordinary"] <= base["ordinary"] or trial["photo"] <= base["photo"]:
            continue
        if name == "gentle28" and any(
            trial[k] < base[k] for k in ("known", "unseen", "iso12800", "shadows")
        ):
            continue
        factors.append(name)
    pairs = rows["pairs28"]
    if (
        pairs["left"] > base["left"]
        and pairs["mesh"] > base["mesh"]
        and pairs["leakage"] <= base["leakage"]
    ):
        factors.append("pairs28")
    noise = rows["noise28"]
    flat = rows.get("flat28")
    selected = (
        "flat28" if flat and all(flat[k] < noise[k] for k in ("green", "chroma")) else "noise28"
    )
    for name in dict.fromkeys((selected, "noise28")):
        trial = rows[name]
        if (
            all(trial[k] > base[k] for k in ("shadows", "iso12800", "repeat"))
            and trial["green"] + trial["chroma"] <= base["green"] + base["chroma"]
        ):
            factors.append(name)
            break
    star = rows["profile28"]
    if star["peak"] < base["peak"] and star["width"] <= 3 and star["spread"] <= base["spread"]:
        factors.append("profile28")
    return factors


def select_combination(finished, teacher, out, work):
    rows = {
        stage: measures(
            ck,
            out
            / ("general28-curve.json" if stage == "general28" else f"{stage}-vs-general28.json"),
            out.parent,
        )
        for stage, ck in finished.items()
    }
    factors = choose(rows)
    decision = {
        "teacher": digest(teacher),
        "run": len(factors) >= 2,
        "factors": factors,
        "selection_source": digest(__file__),
        "measurements": rows,
        "status": "Exploratory recipe only. Native inspection and deployment decisions remain separate.",
    }
    path = work / "synthesis-decision.json"
    if path.exists() and read(path) != decision:
        raise ValueError("Preserve the existing synthesis decision on resume")
    publish(path, decision)
    copy_verified(path, out / path.name, digest(path))
    return decision

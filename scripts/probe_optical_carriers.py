"""Predict untouched CFA sites from raw four-phase carrier discovery and guided complex envelopes."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from fixed_qualitative import REGISTRY, sha
from scipy.ndimage import gaussian_filter, maximum_filter

from demosaic.io import read_raw
from demosaic.lateral_ca import RadialCA


def smooth(data, sigma):
    return gaussian_filter(data, sigma, mode="constant", truncate=3)


def discover(raw, phase, sites, offset, noise, green_only):
    h, w = raw.shape
    freqy, freqx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    win = np.outer(np.hanning(h), np.hanning(w))
    spectra = []
    for j in range(4):
        mask = sites & (phase == j)
        mean = smooth(raw * mask, 7) / smooth(mask.astype(float), 7).clip(1e-7)
        variance = noise[0] * mean.clip(0) + noise[1] + 1e-12
        data = mask * win * np.clip((raw - mean) / np.sqrt(variance), -4, 4)
        # FFT uses the physical Bayer locations, then shifts the origin into green coordinates.
        corr = np.exp(2j * np.pi * (freqx * offset[j][0] + freqy * offset[j][1]))
        spectra.append(np.fft.fft2(data) * corr / np.sqrt(np.sum((win * mask) ** 2)))
    pairs = [green_only] if green_only is not None else list(itertools.combinations(range(4), 2))
    score = sum((spectra[i] * spectra[j].conj()).real for i, j in pairs) / len(pairs)
    radius = np.hypot(freqx, freqy)
    ok = (
        (freqx >= 0)
        & (np.maximum(abs(freqx), abs(freqy)) < 0.245)
        & (radius > 0.037)
        & (radius < 0.32)
    )
    local = score / (1.5 + smooth(np.maximum(score, 0), 3))
    ok &= local == maximum_filter(local, 5)
    peaks = []
    for _ in range(2):
        i = np.unravel_index(np.argmax(np.where(ok, local, -np.inf)), raw.shape)
        if not ok[i] or score[i] < 4.5 or local[i] < 2.5:
            break
        k = np.array([freqx[i], freqy[i]])
        peaks.append(k)
        ok &= abs(freqx * k[1] - freqy * k[0]) > 0.42 * radius * np.linalg.norm(k)
    return peaks


def design_terms(peaks):
    if len(peaks) != 2:
        return peaks
    a, b = peaks
    return [
        *peaks,
        *[
            k
            for k in [2 * a, 2 * b, a + b, a - b]
            if 0.035 < np.linalg.norm(k) and abs(k).sum() < 0.495
        ],
    ]


def estimate_envelope(weights, mask, precision, res, carrier):
    weights = mask * weights * precision
    total = smooth(weights, 13).clip(1e-12)
    value = 2 * smooth(res * weights * carrier.conj(), 13) / total
    # Variance of both quadratures for the normalized Gaussian kernel.
    var = 4 * smooth(weights**2 / precision, 13 / np.sqrt(2)) / (4 * np.pi * 13**2 * total**2)
    return value * np.maximum(0, 1 - var / (abs(value) ** 2 + 1e-13))


def predictions(raw, phase, color, train, xy, offset, noise, terms, nfund, guide):
    y, x = xy
    predictions = {
        a: np.zeros_like(raw, dtype=float) for a in ("base", "fundamental", "targeted", "guided")
    }
    g0, g1 = np.quantile(guide, [0.1, 0.9])
    scale = max((g1 - g0) / 3, 2 * np.sqrt(noise[0] * max(guide.mean(), 0) + noise[1]))
    knots = np.linspace(g0, g1, 4)
    for c in range(3):
        det = color[phase] == c
        mask = train & det
        base = smooth(raw * mask, 7) / smooth(mask.astype(float), 7).clip(1e-8)
        res = raw - base
        for pred in predictions.values():
            pred[det] = base[det]
        for j, k in enumerate(terms):
            # Red/blue cannot distinguish the upper green alias class on their own.
            if c != 1 and np.abs(k).max() > 0.25:
                continue
            dx = np.take([v[0] for v in offset], phase)
            dy = np.take([v[1] for v in offset], phase)
            carrier = np.exp(2j * np.pi * (k[0] * (x - dx) + k[1] * (y - dy)))
            precision = 1 / (noise[0] * base.clip(0) + noise[1] + 1e-12)

            amp = estimate_envelope(1, mask, precision, res, carrier)
            wave = (amp * carrier).real
            if j < nfund:
                predictions["fundamental"][det] += wave[det]
            predictions["targeted"][det] += wave[det]
            guided = np.zeros_like(amp)
            mass = np.zeros_like(raw, dtype=float)
            for knot in knots:
                weights = np.exp(-0.5 * ((guide - knot) / scale).clip(-15, 15) ** 2)
                guided += weights * estimate_envelope(weights, mask, precision, res, carrier)
                mass += weights
            predictions["guided"][det] += (guided * carrier).real[det] / mass[det].clip(1e-10)
    return predictions


def probe(raw, pattern, origin, profile, shape, noise, seed):
    h, w = raw.shape
    y, x = np.indices((h, w)) + np.array([origin[1], origin[0]])[:, None, None]
    phase = (y % 2) * 2 + x % 2
    colors = np.array(["RGB".index(v) for v in pattern])
    offsets = [profile.offset(x.mean(), y.mean(), shape, c) for c in colors]
    # Break detector sites into disjoint discovery, amplitude estimation and test partitions.
    fold = np.random.default_rng(seed).integers(0, 8, size=raw.shape)
    discovery = fold < 3
    train = (fold >= 3) & (fold < 7)
    test = fold == 7
    green = (colors[phase] == 1) & discovery
    guide = smooth(raw * green, 4) / smooth(green.astype(float), 4).clip(1e-8)
    g = tuple(np.flatnonzero(colors == 1))
    zone = np.zeros(raw.shape, dtype=bool)
    zone[12:-12, 12:-12] = True
    rows = {}
    for key, pair in [("green", g), ("six_pairs", None)]:
        peaks = discover(raw, phase, discovery, offsets, noise, pair)
        terms = design_terms(peaks)
        preds = predictions(
            raw, phase, colors, train, (y, x), offsets, noise, terms, len(peaks), guide
        )
        rows[key] = {
            "fundamentals_xy": [k.tolist() for k in peaks],
            "terms_xy": [k.tolist() for k in terms],
            "error_dn16_squared": {},
        }
        for c, name in enumerate("RGB"):
            sites = (colors[phase] == c) & test & zone
            rows[key]["error_dn16_squared"][name] = {
                kind: float(np.mean(((pred[sites] - raw[sites]) * 65535) ** 2))
                for kind, pred in preds.items()
            }
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cfg = json.loads(REGISTRY.read_text())
    fixed = Path("docs/results/spectral-ca-boundary-v1/fixed-run.json")
    records = json.loads(fixed.read_text())["cases"]
    out = {
        "source_sha256": sha(Path(__file__)),
        "registry_sha256": sha(REGISTRY),
        "profile_receipt_sha256": sha(fixed),
        "rows": {},
    }
    for scene, prior, regions in [
        ("cab", "iso6400", ["fine-green-mesh-left", "fine-green-mesh-right"]),
        ("platform", "station-fit", ["overcast-sky", "chain-link-fence", "foliage"]),
        ("plaque", "plaque-fit", ["celebration"]),
    ]:
        spec = cfg["scenes"][scene]
        src = cfg["sources"][spec["input"]]
        path = Path(".cache/fixed-qualitative/sources") / Path(src["path"]).name
        assert sha(path) == src["sha256"]
        raw, meta = read_raw(path)
        for name in regions:
            key = f"{scene}/{prior}/{name}"
            if key not in records:
                continue
            row = records[key]
            x, y, w, h = row["sensor_xywh"]
            # Center a maximum 192x192 sensor window at each registered crop.
            x, y = x + max(0, w - 192) // 2, y + max(0, h - 192) // 2
            crop = raw[y : y + min(h, 192), x : x + min(w, 192)]
            profile = RadialCA(**row["joint_ca"]["profile"])
            out["rows"][key] = {
                "source_sha256": src["sha256"],
                "xywh": [x, y, crop.shape[1], crop.shape[0]],
                "noise": row["noise"],
                "splits": [
                    probe(
                        crop,
                        meta.pattern,
                        (x, y),
                        profile,
                        raw.shape,
                        (row["noise"]["shot"], row["noise"]["read"]),
                        s,
                    )
                    for s in [331324, 519505, 628103]
                ],
            }
            print(key, flush=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

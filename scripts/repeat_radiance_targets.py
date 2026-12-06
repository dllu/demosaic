"""Linear repeat-exposure scores for physical radiance and a common bounded rendering."""

from pathlib import Path

import torch

from evaluate_spectral_repeat_snr import powers
from fixed_qualitative import sha


def score_domains(pred, physical, white, wb, matrix, inverse):
    gain = wb[:, :, None, None]
    rendered = torch.einsum("bij,bjhw->bihw", matrix, pred * gain).clamp(0, 1)
    bounded = torch.einsum("bij,bjhw->bihw", inverse, rendered) / gain
    return {
        "physical": powers(pred, physical),
        "common_bounded_render": powers(bounded, white),
    }


def paired_summary(rows, candidate, profiles, draws):
    import numpy as np

    summary = {}
    for profile in profiles:
        selected = [r["scores"] for r in rows if r["noise"] == profile]
        summary[profile] = {}
        for domain in ("physical", "common_bounded_render"):
            summary[profile][domain] = {}
            for key in ("total_snr_db", "repeat_snr_db"):
                baseline = np.array([s["Quality"][domain][key] for s in selected])
                predicted = np.array([s[candidate][domain][key] for s in selected])
                delta = predicted - baseline
                boot = delta[draws].mean(1)
                summary[profile][domain][key] = dict(
                    quality_mean=float(baseline.mean()),
                    candidate_mean=float(predicted.mean()),
                    mean_delta=float(delta.mean()),
                    wins=int((delta > 0).sum()),
                    paired_95pct=np.percentile(boot, [2.5, 97.5]).tolist(),
                )
    return summary


def provenance():
    return {
        "source_sha256": sha(Path(__file__)),
        "physical": "Unbounded integrated camera radiance before clipping.",
        "common_bounded_render": (
            "Apply the same white balance and camera-to-linear-sRGB matrix to each "
            "output, bound RGB to [0,1], and invert the color transform before scoring "
            "against the reference-white camera target."
        ),
    }

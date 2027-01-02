"""Source-bound camera-linear crops and paired supervision for the detail continuation."""

import json
from pathlib import Path

import numpy as np
import torch
from backbone_training_data import DOMAINS, VerifiedPhotos, source_order
from benchmark_sensor_backbones import ROOT, digest
from coupled_sensor_training import coupled_observation
from naf_sensor_training import native_labels
from nafnet_continuation_data import ContinuationBatches, read
from torch.nn import functional as F
from unified_frame_training import calibrate_adc
from unified_training_data import PROFILES, native

from demosaic.cfa import mosaic
from demosaic.unified_gat import signed_gat


class CameraBank:
    def __init__(self, root, expected):
        if digest(root / "receipt.json") != expected:
            raise ValueError("Camera-linear release differs from the reviewed split")
        receipt = read(root / "receipt.json")
        self.rows = []
        for name, sha in sorted(receipt["files"].items()):
            if digest(root / name) != sha:
                raise ValueError("Camera-linear training roster changed")
            with (root / name).open() as stream:
                self.rows.extend(map(json.loads, stream))
        if (
            len(self.rows) != receipt["sources"]
            or len({r["id"] for r in self.rows}) != len(self.rows)
            or any(r["split"] != "train" for r in self.rows)
        ):
            raise ValueError("Unexpected camera-linear membership")
        self.verified = VerifiedPhotos(ROOT / "verified-photos.sqlite3")

    def batch(self, first, n, rng):
        result = {"camera_rgb": [], "wb": [], "matrix": []}
        for pos in range(first, first + n):
            epoch, i = divmod(pos, len(self.rows))
            row = self.rows[source_order(epoch, len(self.rows))[i]]
            path = Path(row["cache"])
            self.verified.check(path, row["cache_sha256"])
            image = np.load(path, mmap_mode="r", allow_pickle=False)
            if list(image.shape) != row["shape"] or image.dtype != np.float32:
                raise ValueError("Expected the binned linear camera cache")
            y, x = (int(rng.integers(s - 255)) for s in image.shape[:2])
            patch = np.rot90(image[y : y + 256, x : x + 256], int(rng.integers(4)))
            if rng.integers(2):
                patch = patch[::-1]
            result["camera_rgb"].append(patch.transpose(2, 0, 1))
            result["wb"].append(row["camera"]["white_balance"])
            result["matrix"].append(row["camera"]["camera_to_srgb"])
        return {
            k: torch.as_tensor(np.stack(v), device="cuda", dtype=torch.float32)
            for k, v in result.items()
        }


def strand_pair(rgb, g, *, fine=False, general_geometry=False, extended=False):
    """Render a finite change to one family of crossing strands at 2x, then integrate."""
    n, _, h, w = rgb.shape

    def draw(c=1):
        return torch.rand(n, c, 1, 1, device=rgb.device, generator=g)

    y, x = torch.meshgrid(
        *[(torch.arange(2 * s, device=rgb.device) + 0.5 - s) * 0.5 for s in (h, w)], indexing="ij"
    )
    angle = (
        (35 + 20 * draw()) * (torch.pi / 180)
        if fine and not general_geometry
        else draw() * torch.pi
    )

    def coords(a):
        return x * a.cos() + y * a.sin(), y * a.cos() - x * a.sin()

    def strand(normal, period, width):
        d = (normal / period + 0.5).remainder(1).sub(0.5).abs() * period
        return (0.5 + 2 * (width * 0.5 - d)).clamp(0, 1)

    u, v = coords(angle)
    if general_geometry:
        # Rotate the whole pair freely. Include shallow crossings, independent
        # curvature and varying local pitch, retaining some straight families.
        other, cross = coords(angle + (12 + 156 * draw()) * torch.pi / 180)

        def deform(tangent, normal):
            t = tangent / max(h, w)
            curve = (draw() - 0.5) * 0.9 * (draw() < 0.5)
            perspective = (draw() - 0.5) * 0.6
            return normal * (1 + perspective * t) + curve * t * tangent

        v = deform(u, v)
        cross = deform(other, cross)
    else:
        _, cross = coords(
            -(35 + 20 * draw()) * (torch.pi / 180) if fine else angle + 0.55 + draw() * 2
        )
    if fine:
        width = 0.35 + 0.85 * draw()
        # Include longer pitch too. The measured cab peaks span several frequencies.
        period = 2.5 + 3.5 * draw() + 3.5 * (draw() < 0.25)
        if extended:
            period = torch.where(draw() < 0.5, 6 + 6 * draw(), period)
    else:
        width = 0.45 + 2.1 * draw()
        period = 4.5 + 18 * draw()
    phase = v + draw() * period
    fixed = strand(cross + draw() * period, period * (0.8 + 0.6 * draw()), width) * (draw() > 0.15)
    wire_period = period
    if extended:
        # A single filament with no repeated neighbors or crossing family.
        single = draw() < 0.15
        phase = torch.where(single, v + draw() - 0.5, phase)
        wire_period = torch.where(single, 4 * max(h, w), period)
        fixed = torch.where(single, 0.0, fixed)
    wire = strand(phase, wire_period, width)
    # Some pairs remove a segment, others move it or change just its color.
    gate = ((u - (draw() - 0.5) * w * 0.6).abs() < 4 + draw() * w * 0.24) & (
        phase.abs() < period * (0.5 + 3 * draw())
    )
    mode = draw()
    changed = torch.where(
        gate,
        torch.where(
            mode < 0.45,
            0.0,
            torch.where(
                mode < 0.78,
                strand(phase + width * (0.6 + draw()), wire_period, width),
                wire,
            ),
        ),
        wire,
    )
    level = rgb.mean((-2, -1), keepdim=True).clamp_min(0.0005)
    tint = level * torch.exp2(3 * draw() - 1.8 + 1.6 * (draw(3) - 0.5))
    other = tint * torch.exp2(2 * draw(3) - 1)

    if fine:
        # The second state of some pairs has no wires at all. Keep the
        # perturbation local so distant response still has a negative control.
        empty = draw() < 0.2
        wire = torch.where(empty, wire * gate, wire)
        changed = torch.where(empty, 0.0, changed)
        fixed = torch.where(empty, 0.0, fixed)
        opacity = 0.08 + 0.25 * draw()
        wire, changed, fixed = (m * opacity for m in (wire, changed, fixed))

    # Match the point spread across changed and unchanged states. Draw one
    # additional, finite blur for both families, including single-strand nulls.
    blur = 0.4
    if extended:
        blur = 0.1 + 0.8 * draw()

    def render(mask, color):
        # Finite support, including the attenuated edge on a neighboring pixel.
        a = F.avg_pool2d(mask, 2)
        value = F.avg_pool2d(mask * color, 2)
        composite = rgb * (1 - a) + value
        return torch.lerp(
            composite, F.avg_pool2d(F.pad(composite, (1, 1, 1, 1), mode="replicate"), 3, 1), blur
        )

    natural = rgb
    back = F.avg_pool2d(fixed, 2)
    rgb = torch.lerp(rgb, level * torch.exp2(2 * draw(3) - 1), back)
    pair = torch.cat(
        (render(wire, tint), render(changed, torch.where(gate & (mode >= 0.78), other, tint)))
    )
    if extended:
        # Also change natural fine structure locally on the same background.
        # This covers irregular detail that cannot be represented by a lattice.
        smooth = F.avg_pool2d(natural, 3, 1, 1, count_include_pad=False)
        patch = F.avg_pool2d(gate.float(), 2)
        texture = torch.cat((natural, torch.lerp(natural, smooth, patch)))
        pair = torch.where((draw() < 0.25).repeat(2, 1, 1, 1), texture, pair)
    return pair


def synthesis_plan(config, choices):
    """Compose only tested differences. Flat28 already includes Noise28."""
    available = {"gentle28", "encoder30", "flat28", *config["refinement_trials"]}
    if (
        len(set(choices)) != len(choices)
        or len(choices) < 2
        or not set(choices) <= available
        or {"noise28", "flat28"}.issubset(choices)
    ):
        raise ValueError("Expected distinct, compatible refinement factors")
    control = stage_plan(config, "general28")
    changes = {}
    for name in choices:
        trial = stage_plan(config, name)
        delta = {k: v for k, v in trial.items() if k != "run_name" and v != control.get(k)}
        if not delta or changes.keys() & delta.keys():
            raise ValueError("Overlapping or empty refinement factors")
        changes.update(delta)
    return {**control, **changes, "run_name": config["synthesis"]["run_name"], "factors": choices}


def stage_plan(config, stage):
    if stage in config.get("recovery_trials", ()):
        from nafnet_recovery import resolved_plan

        return resolved_plan(config, stage, ROOT / "dec26/recovery")
    if stage == "synthesis":
        path = ROOT / "dec26/synthesis-decision.json"
        decision = read(path)
        if not decision["run"] or decision["teacher"] != config["selective"]["teacher_sha256"]:
            raise ValueError("No verified combination selected")
        return {**synthesis_plan(config, decision["factors"]), "selection_sha256": digest(path)}
    if any(
        stage in config.get(k, ())
        for k in ("capacity_trials", "refinement_trials", "conditional_trials")
    ):
        changes = config[stage].copy()
        plan = stage_plan(config, changes.pop("base"))
        if "last_encoder" in changes:
            # The inherited list also belongs to the frozen 26-block control.
            plan["student_blocks"] = plan["student_blocks"].copy()
            plan["student_blocks"][3] = changes.pop("last_encoder")
        if "scales" in changes:
            plan["sensor_architecture"]["scales"] = changes.pop("scales")
        return {**plan, **changes}
    if stage in config.get("learned_trials", ()):
        plan = stage_plan(config, "mosaic")
        plan.update(config["generalbase"])
        if stage == "innovation":
            plan["run_name"] = config[stage]["run_name"]
            plan["sensor_architecture"]["decoder"] = config[stage]["decoder"]
        return plan
    if stage in config.get("sensor_trials", ()):
        plan = stage_plan(config, "profiles")
        del plan["pool_windows"]
        plan.update(config[stage])
        plan["sensor_architecture"] = {
            "version": "overlap96-v1",
            "scales": plan.pop("scales"),
            "decoder": plan.pop("decoder"),
        }
        return plan
    if stage in config.get("reconstruction", ()):
        plan = stage_plan(config, "film")
        for key in config["reconstruction"]:
            plan.update(config[key])
            if key == stage:
                if plan.get("screen_blocks"):
                    plan["reference_blocks"] = plan.pop("student_blocks")
                return plan
    if stage in config.get("pilots", ()):
        plan = stage_plan(config, "envelope")
        for key in config["pilots"]:
            plan.update(config[key])
            if key == stage:
                return plan
    if stage in config.get("followups", ()):
        return {**config["selective"], **config[stage]}
    return config[stage]


def read_offsets(raw, variance, generator, *, pedestal=False):
    """Perturb black level and read lines in physical sensor order before ADC rounding."""
    n, _, h, w = raw.shape

    def draw(shape, limit):
        gain = torch.rand((n, 1, 1, 1), device=raw.device, generator=generator)
        noise = torch.randn((n, *shape), device=raw.device, generator=generator)
        return limit * gain * noise

    if pedestal:
        phases = raw.new_empty(n, 4, 1, 1).uniform_(-0.25, 0.25, generator=generator)
    else:
        phases = draw((4, 1, 1), 0.15)
    rows = draw((2, h, 1), 0.20).repeat_interleave(2, 1)
    cols = draw((2, 1, w), 0.08).repeat(1, 2, 1, 1)
    return (phases + rows + cols) * variance.sqrt()[:, None, None, None]


def acquire(
    rgb,
    colors,
    wb,
    matrix,
    profile,
    g,
    tails,
    *,
    repeat,
    offsets=None,
    fine=False,
    pedestal=False,
    general_geometry=False,
    paired_detail=False,
):
    shot, read = profile
    k = 4 if repeat else 2

    def shared(x):
        return torch.cat([x] * k)

    if paired_detail:
        if repeat or len(rgb) != 1:
            raise ValueError("Paired detail needs one background and two states")
        # A0, A1, B0, B1. Coupled Poisson, read and tail draws pair A0/B0
        # and A1/B1. The two reads of each state are independent.
        target = strand_pair(rgb, g, fine=fine, general_geometry=True, extended=True)
        target = target.repeat_interleave(2, 0)
        colors, wb, matrix = (t.repeat_interleave(2, 0) for t in (colors, wb, matrix))
    else:
        target = (
            shared(rgb)
            if repeat
            else strand_pair(rgb, g, fine=fine, general_geometry=general_geometry)
        )
    colors = shared(colors)
    mean = mosaic(target, colors).clamp_min(0)
    a, v = (rgb.new_full((len(target),), s) for s in (shot, read))
    if repeat:
        raw = (
            torch.poisson(mean / shot, generator=g) * shot
            + torch.randn(mean.shape, device=rgb.device, generator=g) * read**0.5
        )
    else:
        raw = coupled_observation(mean, a, v, g, states=2)
    b = native_labels(
        raw.clamp_min(-0.025), colors, target, shared(wb), shared(matrix), a, v, "photo"
    )
    if not repeat:
        b.update(detector_expectation=mean, optical_pair=True)
    if tails is not None:
        tails.apply(b, g, negative_only=True)
    if paired_detail:
        calibrate_adc(b, g, repeats_per_scene=4)
        del b["optical_pair"]
        b["paired_detail"] = True
    elif repeat:
        if len(rgb) != 1:
            raise ValueError("One scene per group of four independent reads")
        if offsets is not None:
            b["raw"] = (b["raw"] + read_offsets(b["raw"], v, offsets, pedestal=pedestal)).clamp_min(
                -0.025
            )
        calibrate_adc(b, g, repeats_per_scene=4)
    else:
        calibrate_adc(b, g, states=2)
        del b["optical_pair"]
    b["domain"] = "repeat" if repeat else "strand"
    return b


def detail_domain(step, seed, curriculum, *, optical_slots=True, restore_photo_share=False):
    """Preserve every measured, optical, native, pixel-shift and flat slot."""
    if optical_slots and step % 4 == 0:
        return "optical"
    domain = DOMAINS[(step + 320000 - 1) % len(DOMAINS)]
    if domain != "photo":
        return domain
    choice = np.random.default_rng(seed).random()
    # Only 55 of 100 updates remain eligible after the optical override.
    repeat, strand = (25 / 55, 20 / 55) if curriculum and not restore_photo_share else (0.22, 0.18)
    if choice < repeat:
        return "repeat"
    if choice < repeat + strand:
        return "fine" if curriculum and choice >= repeat + strand / 2 else "strand"
    return domain


class DetailBatches(ContinuationBatches):
    def __init__(self, photos, sources, tails, config):
        super().__init__(photos, sources, tails)
        sha = config["raw_receipt_sha256"]
        self.native = CameraBank(Path(config["raw_release"]), sha)
        self.sources["camera_linear"] = sha

    def detail(
        self,
        step,
        offset,
        n,
        size,
        effective,
        *,
        structured_noise=False,
        curriculum=False,
        restore_photo_share=False,
        general_geometry=False,
        paired_detail=False,
    ):
        absolute = step + 320000
        seed = self.sampler.seed + 8192 * absolute
        # The student dispatcher already took optical slots. Original Detail
        # and the pruning calibration use all updates, including every fourth.
        domain = detail_domain(
            step, seed, curriculum, optical_slots=False, restore_photo_share=restore_photo_share
        )
        if domain not in ("repeat", "strand", "fine"):
            return self.batch(absolute, offset, n, size, effective)
        if n != 4:
            raise ValueError("Detail training requires microbatches of four")
        repeat, fine = domain == "repeat", domain == "fine"
        rng = np.random.default_rng(seed + offset + 1)
        g = torch.Generator(device="cuda").manual_seed(seed + offset)
        img = self.photos(
            absolute * effective + offset, 1 if repeat or paired_detail else 2, size, None
        )
        dark = fine or (curriculum and repeat and rng.random() < 0.5)
        profile = PROFILES[int(rng.integers(5 if dark else 4 if repeat else 0, len(PROFILES)))]
        _, colors, wb, rgb, matrix = native(
            img,
            size,
            g,
            *profile,
            return_matrix=True,
            natural_exposure=True,
            sensor_radiance=True,
            exposure_range=(-4.0, -1.5) if dark else (-4.0, 0.5) if repeat else (-3.2, 2.0),
            natural_fraction=0.0 if dark else 0.25 if repeat else 0.5,
            quantize=False,
        )
        # Keep photons, tail draws and ADC settings matched across all four arms.
        offsets = None
        if repeat and structured_noise:
            offsets = torch.Generator(device=g.device).manual_seed((seed + offset) ^ 0x6C3815)
        return acquire(
            rgb,
            colors,
            wb,
            matrix,
            profile,
            g,
            self.tails,
            repeat=repeat,
            offsets=offsets,
            fine=fine,
            pedestal=curriculum,
            general_geometry=general_geometry,
            paired_detail=paired_detail and not repeat,
        )


def ring_risk(response, changed, scale):
    """Give distant leakage its own cost, unaffected by the near field's pixel count."""
    # Dilate on the uncropped target, then score the valid response interior.
    # Two separable passes avoid a 193x193 square pool.
    near = changed
    previous = 0
    costs = []
    normalized = (response / (0.01 * scale)).square()
    for radius in (6, 12, 24, 48, 96):
        r = radius - previous
        wide = F.max_pool2d(near, (1, 2 * r + 1), 1, (0, r))
        wide = F.max_pool2d(wide, (2 * r + 1, 1), 1, (r, 0))
        if previous:
            mask = (wide - near)[..., 8:-8, 8:-8]
            area = mask.sum((-2, -1)).clamp_min(1)
            costs.append(torch.log1p((normalized * mask).sum((-2, -1)) / area))
        previous, near = radius, wide
    return torch.stack(costs).mean()


def detail_risk(z, b, *, ring_loss=False, multiscale=False):
    """Separate noise variance from mean error, or regress the signed paired response."""
    full = signed_gat(b["target"], b["shot"], b["read"])
    target = full[..., 8:-8, 8:-8]
    z = z[..., 8:-8, 8:-8]
    scale = 0.006 + 0.5 * b["shot"][:, None, None, None].sqrt()
    if b["domain"] == "repeat":
        err = (z - target) / scale
        contrast = target[:1] - F.avg_pool2d(target[:1], 5, 1, 2, count_include_pad=False)
        smooth = 1 / (1 + (contrast / (0.25 * scale[:1])).square())
        variance = err.var(0, unbiased=True)
        risk = torch.log1p(err.mean(0).square().mean()) + torch.log1p((variance * smooth).mean())
        if multiscale:
            # Variance of the pooled error measures coherent variation across
            # reads. The pooled mean also detects a bias shared by every read.
            costs = []
            for k in (2, 4, 8):
                pooled = F.avg_pool2d(err, k)
                weight = F.avg_pool2d(smooth, k)
                power = pooled.var(0) + pooled.mean(0).square()
                costs.append(torch.log1p((weight * power).mean()))
            risk = risk + torch.stack(costs).mean()
        return risk
    a, c = target.chunk(2)
    actual = a - c
    a, c = z.chunk(2)
    response = a - c
    changed = (actual.abs().amax(1, keepdim=True) > 1e-7).float()
    area = changed.sum((-2, -1), keepdim=True).clamp_min(1)
    power = actual.square().sum((-2, -1), keepdim=True) / area
    floor = (0.12 * scale[: len(a)]).square()
    error = ((response - actual).square() * changed).sum((-2, -1), keepdim=True) / area
    outside = 1 - F.max_pool2d(changed, 5, 1, 2)
    leak = (response.square() * outside).sum((-2, -1), keepdim=True) / area
    risk = (
        torch.log1p(error / (power + floor)) + 0.35 * torch.log1p(leak / (0.02 * power + floor))
    ).mean()
    if ring_loss:
        left, right = full.chunk(2)
        support = ((left - right).abs().amax(1, keepdim=True) > 1e-7).float()
        risk = risk + 0.15 * ring_risk(response, support, scale[: len(a)])
    return risk

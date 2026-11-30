"""Batched CUDA rejection tests for the scene-detail CPU estimators."""

from itertools import batched

import numpy as np
import torch
from torch.nn import functional as F

from .scene_carrier import CELL, FIELD, _geometry


def _indices(device, n, radius):
    padded = torch.arange(-radius, n + radius, device=device).remainder(2 * n)
    return torch.minimum(padded, 2 * n - 1 - padded)


def _windows(image, origins, side):
    # Gather bounded batches on the device. Each window has its own reflected halo.
    coords = torch.tensor(origins, device=image.device, dtype=torch.long)
    offset = torch.arange(side, device=image.device)
    yy = coords[:, 1, None] + offset
    xx = coords[:, 0, None] + offset
    return image[:, yy[:, :, None], xx[:, None, :]].permute(1, 0, 2, 3)


@torch.inference_mode()
def rejected_windows(packed, colors, cells, windows, shot, read, device):
    """Conservative gates leave the final fits, pixel arithmetic and marginal decisions to CPU."""
    image = torch.from_numpy(packed).to(device=device, dtype=torch.float32)
    blocked = F.avg_pool2d(image[None], 4, stride=4)[0]
    rejected_planes = set()
    for n, boxes in windows.items():
        k = n // 8
        coord = (torch.arange(k, device=device).float() + 0.5 - k / 2) * 4
        for group in batched(boxes, max(4, 262144 // (k * k))):
            values = _windows(blocked, [(x // 8, y // 8) for x, y in group], k)
            center = values.mean((-2, -1), keepdim=True)
            dx = (values * coord).mean((-2, -1), keepdim=True) / coord.square().mean()
            dy = (values * coord[:, None]).mean((-2, -1), keepdim=True) / coord.square().mean()
            plane = center + dx * coord + dy * coord[:, None]
            # Add a signal-domain margin for FP32 reduction and interpolation.
            margin = 2e-5 * (1 + values.abs().amax((-2, -1), keepdim=True))
            sd = (shot * plane.clamp_min(0) + read + 1e-12).sqrt() / 4
            reject = (
                ((values - plane).abs() > 5.5 * sd + margin)
                | (plane < -margin)
                | (plane > 0.9 + margin)
            )
            rejected_planes.update(
                (x, y, n) for (x, y), flag in zip(group, reject.flatten(1).any(1).tolist()) if flag
            )

    planes = np.flatnonzero(np.asarray(colors) == 1)
    green = image[planes.tolist()]
    proposed, rejected_mesh = mesh_candidates(green, planes, cells, shot, read, packed, colors)
    if min(image.shape[-2:]) < FIELD // 2 or not cells:
        return rejected_planes, set(), proposed, rejected_mesh
    device = image.device
    taper, yy, xx, plus, minus = [torch.from_numpy(a).to(device) for a in _geometry()]
    both = plus | minus
    idx = _indices(device, FIELD // 2, 8)
    kernel = torch.arange(-8, 9, device=device).float()
    kernel = (-kernel.square() / (2 * 2.5**2)).exp()
    kernel /= kernel.sum()
    rejected_cells = set()
    h, w = packed.shape[-2:]
    for group in batched(cells, 16):
        origins = [
            (min(max(x - 176, 0), 2 * w - FIELD), min(max(y - 176, 0), 2 * h - FIELD))
            for x, y in group
        ]
        values = _windows(green, [(x // 2, y // 2) for x, y in origins], FIELD // 2)
        loc = torch.tensor(
            [(x - l, y - t) for (x, y), (l, t) in zip(group, origins)], device=device
        )[:, :, None, None]
        rx, ry = loc.unbind(1)
        mask = taper * (
            (xx < rx - 20) | (xx >= rx + CELL + 20) | (yy < ry - 20) | (yy >= ry + CELL + 20)
        )
        field = values.reshape(-1, 1, FIELD // 2, FIELD // 2)
        smooth = F.conv2d(field.index_select(-2, idx), kernel.view(1, 1, -1, 1))
        smooth = F.conv2d(smooth.index_select(-1, idx), kernel.view(1, 1, 1, -1))
        high = values - smooth.reshape_as(values)
        power = torch.fft.rfft2(high.mean(1) * mask, s=(FIELD, FIELD)).abs().square()
        var = (
            (values.mean(1) * mask.square()).sum((-2, -1)) * shot
            + read * mask.square().sum((-2, -1))
        ).clamp_min(1e-9) * 0.5
        noise = torch.maximum(var, power[:, both].median(1).values / np.log(2))
        reject = mask.sum((-2, -1)) < 999
        quad = 2 * (yy >= ry + CELL // 2).int() + (xx >= rx + CELL // 2).int()
        for band in (plus, minus):
            peaks, indices = power.masked_fill(~band, -1).flatten(1).topk(2, dim=1)
            reject |= peaks[:, 0] < 17.8 * noise
            iy, ix = indices[:, 0] // power.shape[-1], indices[:, 0] % power.shape[-1]
            bi = torch.arange(len(group), device=device)

            def offset(a, b, c):
                a, b, c = [v.clamp_min(1e-16).log() for v in (a, b, c)]
                return 0.5 * ((a - c) / (a + c - 2 * b).clamp_max(-1e-9)).clamp(-1, 1)

            center = power[bi, iy, ix]
            dx = offset(power[bi, iy, ix - 1], center, power[bi, iy, ix + 1])
            dy = offset(power[bi, iy - 1, ix], center, power[bi, iy + 1, ix])
            fx = ((ix + dx) / (2 * FIELD))[:, None, None]
            fy = ((torch.where(iy < FIELD // 2, iy, iy - FIELD) + dy) / (2 * FIELD))[:, None, None]
            angle = -2 * np.pi * (fx * xx + fy * yy)
            phase = torch.polar(torch.ones_like(angle), angle)
            coeff = 0
            for i, p in enumerate(planes):
                shift = -2 * np.pi * (fx * (int(p) % 2) + fy * (int(p) // 2))
                coeff = coeff + high[:, i] * phase * torch.polar(torch.ones_like(shift), shift)
            coeff = coeff * mask
            votes = torch.stack([(coeff * (quad == i)).sum((-2, -1)) for i in range(4)], 1)
            total = votes.sum(1)
            amplitude = total.abs()
            scores = (votes * total.conj()[:, None]).real
            stable = peaks[:, 0] > 1.002 * peaks[:, 1]
            reject |= stable & (
                (amplitude < 0.82 * votes.abs().sum(1))
                | (scores.amin(1) < 0.025 * amplitude.square())
                | ((scores > 0.10 * amplitude.square()[:, None]).sum(1) < 3)
            )
        rejected_cells.update(cell for cell, flag in zip(group, reject.tolist()) if flag)
    return rejected_planes, rejected_cells, proposed, rejected_mesh


def mesh_candidates(green, planes, cells, shot, read, packed, colors):
    """Reproduce the local proposal and veto donors with incompatible peak bins."""
    from . import mesh_carrier_fit as mesh
    from .scene_plane import _periodic_query

    device = green.device
    if not cells:
        return set(), set()
    taper = torch.hann_window(80, periodic=False, device=device, dtype=torch.float64)
    taper = taper[:, None] * taper
    fx = torch.fft.rfftfreq(80, d=2, device=device, dtype=torch.float64)
    fy = torch.fft.fftfreq(80, d=2, device=device, dtype=torch.float64)[:, None]
    radius = (fx.square() + fy.square()).sqrt()
    band = (radius >= 0.077) & (radius <= 0.195) & (fy.abs() > 0.26 * fx) & (fy.abs() < 3.8 * fx)
    proposed = []
    for group in batched(cells, 64):
        values = _windows(green, [(x // 2, y // 2) for x, y in group], 80).mean(1)
        mean = (values * taper).sum((-2, -1)) / taper.sum()
        fft = torch.fft.rfft2((values - mean[:, None, None]) * taper)
        var = (shot * values.mean((-2, -1)).clamp_min(0) + read) * 0.5
        power = fft.abs().square() / (
            var.double().clamp_min(1e-12)[:, None, None] * taper.square().sum()
        )
        score = torch.minimum(power[:, band & (fy > 0)].amax(1), power[:, band & (fy < 0)].amax(1))
        for (x, y), value in zip(group, score.tolist()):
            if abs(value - 10) < 0.0001:
                active = _periodic_query(packed, colors, x, y, shot, read)
            else:
                active = value >= 10
            if active:
                proposed.append((x, y))
    h, w = [2 * n for n in green.shape[-2:]]
    interior = []
    rejected = set()
    for x, y in proposed:
        boxes = mesh._donor_boxes(x, y, 0)
        if any(a < 0 or b < 0 or a + 128 > w or b + 128 > h for a, b in boxes):
            rejected.add((x, y))
        else:
            interior.append((x, y))
    taper = torch.from_numpy(mesh._DONOR_TAPER).to(device)
    moves = torch.stack(
        [torch.from_numpy(mesh._donor_phase(int(p) // 2, int(p) % 2)).to(device) for p in planes]
    )
    norm = taper.square().sum().sqrt()
    sectors = torch.from_numpy(np.stack(mesh._SECTORS)).to(device)
    search = torch.from_numpy(mesh._SEARCH).to(device)
    fx = torch.from_numpy(mesh._FX).to(device)
    fy = torch.from_numpy(mesh._FY).to(device)
    for group in batched(interior, 12):
        coords = [(a // 2, b // 2) for x, y in group for a, b in mesh._donor_boxes(x, y, 0)]
        values = _windows(green, coords, 64)
        field = (values - (values * taper).sum((-2, -1), keepdim=True) / taper.sum()) * taper
        response = torch.fft.fft2(field, s=(256, 256)) * moves / norm
        banks = response.mean(1).abs().square().reshape(len(group), 4, 256, 256)
        banks = banks / banks[:, :, search].mean(-1).clamp_min(1e-10)[..., None, None]
        banks = torch.cat((banks, banks.mean(1, keepdim=True)), 1)
        indices = []
        stable = None
        for sector in sectors:
            peaks, index = banks.masked_fill(~sector, -1).flatten(2).topk(2, dim=-1)
            decisive = (peaks[..., 0] > 1.002 * peaks[..., 1]).all(1)
            stable = decisive if stable is None else stable & decisive
            pos = index[..., 0]
            indices.append(torch.stack((fx.flatten()[pos], fy.flatten()[pos]), -1))
        pairs = torch.stack(indices, 2)
        pair = pairs[:, -1]
        counts = (
            (torch.linalg.vector_norm(pairs[:, :4] - pair[:, None], dim=-1) <= 0.009).all(-1).any(1)
        )
        radial = torch.linalg.vector_norm(pair, dim=-1)
        angle = (pair[..., 1] / pair[..., 0]).abs()
        valid = counts & (
            (radial >= 0.077) & (radial <= 0.195) & (angle >= 0.26) & (angle <= 3.8)
        ).all(1)
        rejected.update(cell for cell, flag in zip(group, (~valid & stable).tolist()) if flag)
    return set(proposed), rejected

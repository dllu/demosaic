"""Radial lens draws shared by positive and negative sensor-training interventions."""

import torch
from torch.nn import functional as F

from demosaic.ca_optics import displacement


def training_lens(
    batch,
    size,
    generator,
    *,
    device,
    pairs=False,
    return_truth=False,
    share_optics=False,
    decentered=False,
):
    """Return a pre-sampling optical warp and its independently perturbed correction field."""

    def draw(*shape):
        return torch.rand(batch, *shape, generator=generator, device=device)

    extent = torch.tensor([6000.0, 4000.0], device=device)[None, :, None, None]
    origin = draw(2, 1, 1) * (extent - size) - extent / 2
    half_diagonal = extent.norm(dim=1, keepdim=True) / 2
    coeff = (2 * draw(2, 2) - 1) * torch.tensor([3.6, 1.8], device=device)
    coeff *= draw(1, 1) > 0.12
    if share_optics:
        coeff = coeff[:1].expand_as(coeff)
    prior = coeff * (0.85 + 0.30 * draw(2, 1))
    available = (draw(1, 1, 1) >= 0.30).float()

    if decentered:
        translation = (draw(2, 2) - 0.5) * 1.2 * (draw(1, 1) > 0.4)
        estimate = translation * (0.85 + 0.30 * draw(2, 1))

    def field(scale, coefficient, inverse, *, predicted=False):
        axis = (torch.arange(size * scale, device=device) + 0.5) / scale - 0.5
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        tx, ty = 0.0, 0.0
        if decentered:
            t = estimate if predicted else translation
            tx, ty = t[..., None, None].unbind(2)
        # Invert detector = radial(green) + translation in the same order as the forward map.
        dx, dy = displacement(
            x + origin[:, :1] - (tx if inverse else 0),
            y + origin[:, 1:] - (ty if inverse else 0),
            half_diagonal,
            coefficient,
            inverse,
        )
        if decentered:
            dx, dy = (dx - tx, dy - ty) if inverse else (dx + tx, dy + ty)
        return x, y, dx, dy

    def warp(image):
        scale = image.shape[-1] // size
        x, y, dx, dy = field(scale, coeff, True)
        # Green defines detector coordinates. The intervention pair shares its complete lens.
        zero = torch.zeros_like(dx[:, 0])
        dx = torch.stack((dx[:, 0], zero, dx[:, 1]), 1)
        dy = torch.stack((dy[:, 0], zero, dy[:, 1]), 1)
        grid = torch.stack(((x + dx + 0.5) * 2 / size - 1, (y + dy + 0.5) * 2 / size - 1), -1)
        if pairs:
            grid = torch.cat((grid, grid))
        n = image.shape[-1]
        return F.grid_sample(
            image.reshape(-1, 1, n, n),
            grid.reshape(-1, n, n, 2),
            padding_mode="border",
            align_corners=False,
        ).reshape_as(image)

    frame = torch.cat(
        (
            origin.flatten(1) / half_diagonal.reshape(1, 1),
            half_diagonal.reciprocal().expand(batch, 1, 1, 1).flatten(1),
        ),
        1,
    )
    warp.sensor_frame = torch.cat((frame, frame)) if pairs else frame
    _, _, dx, dy = field(1, prior, False, predicted=True)
    correction = torch.stack((dx[:, 0], dy[:, 0], dx[:, 1], dy[:, 1]), 1) * available
    if pairs:
        correction, available = (torch.cat((v, v)) for v in (correction, available))
    if return_truth:
        _, _, x, y = field(1, coeff, False)
        truth = torch.stack((x[:, 0], y[:, 0], x[:, 1], y[:, 1]), 1)
        return warp, correction, available, torch.cat((truth, truth)) if pairs else truth
    return warp, correction, available

"""Teach optical restoration with the single-decoder model on labeled detector states."""

import torch
from projected_distillation import projected_teacher_loss

from demosaic.unified_gat import signed_gat


@torch.no_grad()
def frame_target(model, batch):
    """Evaluate the frozen optical teacher with the calibration used to expose the Bayer data."""
    model.set_noise(batch["shot"], batch["read"])
    return model(
        batch["raw"],
        None,
        batch["colors"],
        batch["wb"],
        batch["matrix"],
        lens_offsets=batch["truth_field"],
        blur_sigma=batch["sigma"],
        saturation_cutoff=batch["saturation_cutoff"],
        sensor_frame=batch.get("sensor_frame"),
        return_gat=True,
    ).float()


def frame_teacher_loss(student, teacher, batch):
    """Project teacher corrections on exact labels, including the paired optical response."""
    loss = projected_teacher_loss(student, teacher, batch)
    if batch.get("shared_psf"):
        # The two images share every noisy Bayer code. Subtract their predictions
        # in GAT space to isolate what the supplied PSF changes. Score each
        # independently generated pair in the original absolute coordinates.
        n = len(student) // 2
        shot, read = batch["shot"][:n], batch["read"][:n]
        soft = signed_gat(batch["target"][:n], shot, read)

        # Anchor each predicted difference at the clean soft GAT value so the
        # projected loss compares it directly with the known sharp radiance.
        def response(x):
            a, b = x.chunk(2)
            return soft + (b - a)

        labels = {"target": batch["target"][n:], "shot": shot, "read": read}
        loss = (loss + projected_teacher_loss(response(student), response(teacher), labels)) * 0.5
    return loss

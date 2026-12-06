"""Training-only distillation on the shared half-resolution detector grid."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F


def decoder_layer(model):
    if isinstance(getattr(model, "dec", None), torch.nn.ModuleList):
        return model.dec[0]
    trunks = [m for m in model.modules() if type(m).__name__ == "RgbRestorationTrunk"]
    if len(trunks) != 1:
        raise ValueError("Expected one half-resolution RGB decoder stage")
    return trunks[0].m_up2


@contextmanager
def capture_features(student_layer, teacher_layer, *, redraw=False):
    features = {}
    handles = []

    def store(name):
        def hook(module, args, output):
            if name in features and not (redraw and name == "teacher"):
                raise ValueError("Spatial distillation needs a single registered forward pass")
            features[name] = output.detach() if name == "teacher" else output

        return hook

    try:
        for name, layer in (("student", student_layer), ("teacher", teacher_layer)):
            handles.append(layer.register_forward_hook(store(name)))
        yield features
    finally:
        for handle in handles:
            handle.remove()


def spatial_decoder_loss(student, teacher, *, shared_psf=False):
    """Fit a channel map on one set of sites and score its detail on other sites."""
    if student.shape[0] != teacher.shape[0] or student.shape[-2:] != teacher.shape[-2:]:
        raise ValueError("Student and teacher need the same registered spatial grid")
    if shared_psf and len(student) % 2:
        raise ValueError("Paired optical features require complete halves")
    if min(student.shape[-2:]) < 28:
        raise ValueError("The decoder grid needs an interior for the two spatial folds")

    def sites(tensor):
        x = tensor.float()
        high = x - F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)
        return high[..., 5:-5:3, 5:-5:3].flatten(2).transpose(1, 2)

    x, y = sites(student), sites(teacher.detach())
    h, w = (len(range(5, dim - 5, 3)) for dim in student.shape[-2:])
    row = torch.arange(h, device=x.device)[:, None]
    col = torch.arange(w, device=x.device)[None, :]
    fit = ((row // 4 + col // 4) % 2 == 0).flatten()
    n = len(x) // 2 if shared_psf else len(x)

    # Use only the first optical state to identify the change of basis. An
    # independently fitted map for each PSF could hide a missing PSF response.
    with torch.no_grad():
        xf = x[:n, fit].flatten(0, 1)
        yf = y[:n, fit].flatten(0, 1)

        def channel_scale(values):
            power = values.square().mean(0)
            return (power + 0.04 * power.mean() + 1e-9).sqrt()

        sx, sy = channel_scale(xf), channel_scale(yf)
        xf, yf = xf / sx, yf / sy
        covariance = xf.T @ xf / len(xf)
        covariance.diagonal().add_(0.05)
        mapping = torch.linalg.solve(covariance, xf.T @ yf / len(xf))

    pred = (x[:, ~fit] / sx) @ mapping
    expected = y[:, ~fit] / sy
    value = F.smooth_l1_loss(pred, expected, beta=0.5)
    if shared_psf:
        target_delta = expected[n:] - expected[:n]
        # A small teacher response carries less information. Limit its weight
        # using a floor in units of ordinary normalized decoder detail.
        scale = (target_delta.square().mean((1, 2), keepdim=True) + 0.01).sqrt()
        change = (pred[n:] - pred[:n] - target_delta) / scale
        value = (value + F.smooth_l1_loss(change, torch.zeros_like(change), beta=0.5)) / 2
    return value


def distilled_loss(base_loss, net, mentors):
    from naf_sensor_training import SCHEDULE

    student = decoder_layer(net)
    layers = {key: decoder_layer(mentors[key]) for key in ("quality", "frame")}

    def loss(net, head, mentors, context, batch, step, budget, generator, **options):
        slot = options.get("domain_step")
        cycle = SCHEDULE[(step if slot is None else slot) % len(SCHEDULE)]
        optical = cycle == "optical"
        # The lamp generator shares the generic optical target representation
        # but the lamp training slot does not run an optical teacher.
        use = cycle in ("camera", "photo", "paired", "optical") and batch["domain"] != "pixelshift"
        # An orientation ensemble changes the spatial grid for each view.
        if not use or (not optical and options.get("orientation_distillation") and step % 3 == 0):
            return base_loss(net, head, mentors, context, batch, step, budget, generator, **options)
        with capture_features(
            student, layers["frame" if optical else "quality"],
            redraw=options.get("independent_teacher", False),
        ) as features:
            baseline = base_loss(
                net, head, mentors, context, batch, step, budget, generator, **options
            )
        if features.keys() != {"student", "teacher"}:
            raise RuntimeError(
                f"Missing decoder feature on {cycle} at update {step}, keys {list(features)}"
            )
        hint = spatial_decoder_loss(
            features["student"], features["teacher"], shared_psf=batch.get("shared_psf", False)
        )
        return baseline + 0.75 * hint

    return loss

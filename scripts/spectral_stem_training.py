"""Give newly added spectral inputs an independent update scale in a single native convolution."""

import torch


def condition_spectral_inputs(module, scale):
    def scale_new_channels(layer, inputs):
        x = inputs[0]
        return (torch.cat((x[:, :21], x[:, 21:] * scale), dim=1),)

    return module.register_forward_pre_hook(scale_new_channels)


@torch.no_grad()
def change_coordinates(net, ema, optimizer, ratio):
    # The training coordinates change, while the represented function is identical.
    for model in (net, ema):
        model.stem.weight[:, 21:].div_(ratio)
    moment = optimizer.state.get(net.stem.weight, {})
    if "exp_avg" in moment:
        moment["exp_avg"][:, 21:].mul_(ratio)
        moment["exp_avg_sq"][:, 21:].mul_(ratio**2)


def export_weights(ema, scale):
    result = {}
    for name, value in ema.state_dict().items():
        tensor = value.detach()
        if name == "stem.weight" and scale != 1:
            tensor = tensor.clone()
            tensor[:, 21:].mul_(scale)
        result[name] = tensor.half().cpu().contiguous()
    return result

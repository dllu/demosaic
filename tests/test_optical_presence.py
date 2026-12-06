import torch

from demosaic.optical_presence import OpticalPresence
from demosaic.unified_camera_stem import CalibratedLens


def test_presence_uses_one_shared_encoder_and_preserves_supplied_optics():
    torch.manual_seed(6844)
    model = CalibratedLens()
    with torch.no_grad():
        model.displacement_gain.fill_(1)
        model.encoder[-1].bias[:4].fill_(0.3)
    z = torch.rand(2, 4, 32, 48)
    colors = torch.tensor([[0, 1, 1, 2]]).expand(2, -1)
    prior = torch.rand(2, 4, 64, 96)
    known = torch.tensor([0.0, 1.0]).view(2, 1, 1, 1)
    noise = torch.tensor([0.02]).view(1, 1, 1, 1)
    field, sigma = model(z, colors, prior, known, noise)
    coeff = torch.zeros(74, 3)
    coeff[-1] = torch.logit(torch.tensor([0.2, 0.4, 0.8]))
    model.presence = OpticalPresence(
        {
            "layout": "lens64-optics9-v1",
            "mean": [0] * 73,
            "scale": [1] * 73,
            "weights": coeff.tolist(),
        }
    )
    calls = []
    handle = model.encoder[0].register_forward_hook(lambda *args: calls.append(1))
    p, s = model(z, colors, prior, known, noise, evidence=z[:, :1])
    handle.remove()
    assert calls == [1]
    torch.testing.assert_close(
        p[0], field[0] * field.new_tensor([0.2, 0.2, 0.4, 0.4])[:, None, None]
    )
    torch.testing.assert_close(s[0], sigma[0] * 0.8)
    torch.testing.assert_close(p[1], field[1], rtol=0, atol=0)
    torch.testing.assert_close(s[1], sigma[1], rtol=0, atol=0)

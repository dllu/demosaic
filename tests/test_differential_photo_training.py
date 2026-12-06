import torch

from demosaic.cfa import mosaic
from demosaic.unified_gat import signed_gat
from differential_photo_training import differential_exposures, photographed_contrast_risk
from unified_frame_training import calibrate_adc


def batch(shot, read):
    g = torch.Generator().manual_seed(716)
    n, h = 2, 64
    target = torch.rand(n, 3, h, h, generator=g) * 0.3 + 0.03
    colors = torch.tensor([[0, 1, 1, 2], [1, 2, 0, 1]])
    return dict(domain="photo", target=target, mask=None, colors=colors,
                raw=mosaic(target, colors), shot=torch.full((n,), shot),
                read=torch.full((n,), read))


def test_scene_steps_and_adc_share_the_right_source():
    original = batch(0., 0.)
    gen = torch.Generator().manual_seed(105)
    b = differential_exposures(original, gen)
    assert torch.equal(b["raw"], mosaic(b["target"], b["colors"]))
    assert torch.equal(b["target"][::2], b["target"][1::2])
    assert torch.allclose(0.5 * (b["target"][::4] + b["target"][2::4]), original["target"])
    assert (b["target"][::4] != b["target"][2::4]).any()
    calibrate_adc(b, gen, repeats_per_scene=4)
    cutoff = b["saturation_cutoff"].reshape(2, 4, 4, 1, 1)
    assert torch.equal(cutoff, cutoff[:, :1].expand_as(cutoff))
    assert photographed_contrast_risk(signed_gat(b["target"], b["shot"], b["read"]), b) < 1e-8
    missing = b["target"][::4].repeat_interleave(4, dim=0)
    assert photographed_contrast_risk(signed_gat(missing, b["shot"], b["read"]), b) > 0.02


def test_electronic_difference_is_independent_of_the_optical_contrast():
    gen = torch.Generator().manual_seed(616)
    b = differential_exposures(batch(0.001, 0.000007), gen)
    x, y = b["raw"][1::4] - b["raw"][::4], b["raw"][3::4] - b["raw"][2::4]
    # Both read perturbations share the same draw at corresponding detector sites.
    assert torch.allclose(x, y, atol=1e-7)
    assert torch.isclose(x.square().mean(), b["read"][0], rtol=.08)

import torch

from woven_material_training import woven_layers, woven_materials


def test_family_interventions_leave_other_silhouettes_unchanged():
    scene = torch.randint(0, 65535, (2, 152, 180, 3), generator=torch.Generator().manual_seed(7))
    layers, masks, _, _ = woven_layers(scene, 80, torch.Generator().manual_seed(49))
    empty, first, second, both = layers
    for mask, alone, other in zip(masks, (first, second), (second, first), strict=True):
        exterior = (mask == 0).expand_as(empty)
        assert exterior.sum() > 100
        torch.testing.assert_close(alone[exterior], empty[exterior], atol=0, rtol=0)
        torch.testing.assert_close(both[exterior], other[exterior], atol=0, rtol=0)
        assert (alone - empty).abs().max() > 1e-4
    assert all(image.isfinite().all() and image.min() >= 0 for image in layers)


def test_woven_counterfactuals_share_camera_and_optics():
    scene = torch.full((2, 128, 128, 3), 9500)
    draw = woven_materials(scene, 64, torch.Generator().manual_seed(99), (0.0003, 1e-6))
    assert draw["raw"].shape == draw["detector_expectation"].shape == (8, 4, 32, 32)
    assert draw["target"].shape == (8, 3, 64, 64)
    assert draw["unobstructed_opacity"].shape == (2, 2, 64, 64)
    for name in ("colors", "wb", "matrix", "sigma", "truth_field", "sensor_frame"):
        base, *others = draw[name].chunk(4)
        for other in others:
            torch.testing.assert_close(other, base, atol=0, rtol=0)

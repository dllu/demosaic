import torch

from demosaic.optical_conditioning import limited_psf_head, visible_psf_gain


def test_native_psf_requires_an_uncensored_neighborhood_in_every_phase():
    raw = torch.full((2, 4, 17, 21), 0.2)
    cutoff = torch.tensor([0.8, 0.9, 0.75, 1.0]).reshape(1, 4, 1, 1)
    raw[0, 2, 8, 10] = cutoff[0, 2, 0, 0]
    shot = torch.full((2, 1, 1, 1), 0.0002)
    width = torch.ones(2, 3, 1, 1)
    width[1] = 0
    gain = visible_psf_gain(
        raw, cutoff, shot, shot.square(), width, torch.ones_like(raw[:, :1]), 0.5
    )
    assert gain.shape == (2, 1, 34, 42)
    assert gain[0, 0, 12:20, 16:24].count_nonzero() == 0
    assert gain[0, 0, 0, 0] == 0.25
    assert gain[1].count_nonzero() == 0


def test_affine_cfa_planes_and_extrema_are_preserved_up_to_the_boundary():
    y, x = torch.meshgrid(torch.arange(11), torch.arange(14), indexing="ij")
    head = (0.25 * x + 0.5 * y + 11 * (x % 2) - 3 * (y % 2))[None, None]
    torch.testing.assert_close(limited_psf_head(head, torch.ones_like(head)), head)
    peak = torch.zeros_like(head)
    peak[..., 5, 7] = 1
    torch.testing.assert_close(limited_psf_head(peak, torch.ones_like(head)), peak)
    small = peak[..., :2, :3]
    torch.testing.assert_close(limited_psf_head(small, torch.ones_like(small)), small)


def test_native_psf_is_differentiable_and_keeps_the_two_sides_of_a_slope():
    x = torch.linspace(-3, 3, 31)
    wave = x.sigmoid().expand(2, 8, 17, -1).clone().requires_grad_()
    gain = torch.full_like(wave[:, :1], 2)
    result = limited_psf_head(wave, gain)
    assert (result[..., 9] < wave[..., 9]).all()
    assert (result[..., 21] > wave[..., 21]).all()
    assert (result.diff(dim=-1) >= 0).all()
    torch.testing.assert_close(limited_psf_head(wave, gain * 0), wave, rtol=0, atol=0)
    result.sum().backward()
    assert wave.grad.isfinite().all()


def test_camera_stem_evaluates_one_native_projection_with_optional_psf():
    from demosaic.unified_camera_stem import CameraStemGAT

    torch.manual_seed(8753)
    model = CameraStemGAT().eval()
    model.use_spectrum = False
    model.set_noise(0.0002, 0.000001)
    raw = torch.rand(1, 4, 16, 15)
    args = (raw, None, torch.tensor([[0, 1, 1, 2]]))
    count = []
    hook = model.backbone.m_head.register_forward_hook(lambda *args: count.append(True))
    with torch.inference_mode():
        default = model(*args)
        zero = model(*args, blur_sigma=[0, 0, 0])
        model.native_psf_strength = 0.5
        torch.testing.assert_close(model(*args), default, rtol=0, atol=0)
        torch.testing.assert_close(model(*args, blur_sigma=[0, 0, 0]), zero, rtol=0, atol=0)
        actual = model(*args, blur_sigma=[0.8, 0.7, 0.9])
    hook.remove()
    assert actual.shape == (1, 3, 32, 30) and actual.isfinite().all()
    assert len(count) == 5


def test_cuda_limiter_matches_differentiable_form_on_boundaries_and_layouts():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the fused native PSF operator")
    pytest.importorskip("triton")
    for layout in (torch.contiguous_format, torch.channels_last):
        for height, width in ((31, 24), (24, 279), (2, 2), (3, 25), (1, 16)):
            features = torch.randn(2, 4, height, width, device="cuda").contiguous(
                memory_format=layout
            )
            gain = torch.rand(2, 1, height * 2, width * 2, device="cuda")[..., ::2, ::2]
            with torch.enable_grad():
                expected = limited_psf_head(features, gain)
            with torch.inference_mode():
                actual = limited_psf_head(features, gain)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

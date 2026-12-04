import json

import numpy as np
import tifffile
import torch
from scipy.ndimage import gaussian_filter

from demosaic.ca_direct import DirectCA, restore_direct
from demosaic.ca_optics import displacement, observe, optical_blur
from demosaic.cfa import color_indices
from demosaic.lateral_ca import RadialCA


def test_standalone_cli_with_bundled_weights_and_no_encoder(tmp_path, monkeypatch):
    from demosaic import release_models, restore

    monkeypatch.setenv("DEMOSAIC_MODEL_DIR", str(tmp_path / "empty-model-cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    source = tmp_path / "source.npy"
    output = tmp_path / "restored.tif"
    np.save(source, np.arange(67 * 71, dtype=np.uint16).reshape(67, 71))
    args = restore.parser().parse_args(
        [
            "infer",
            str(source),
            str(output),
            "--mode",
            "direct-ca",
            "--pattern",
            "GRBG",
            "--shot",
            "0",
            "--read",
            "0",
            "--roi",
            "3",
            "9",
            "55",
            "37",
        ]
    )
    restore.restore(args)
    receipt = json.loads(output.with_suffix(".json").read_text())
    assert receipt["mode"] == "direct-ca"
    assert receipt["checkpoint_sha256"] == release_models.DIRECT_CA_SHA256
    assert receipt["joint_ca"]["nominal_source"] == "identity"
    assert tifffile.imread(output).shape == (37, 55, 3)
    assert not (tmp_path / "empty-model-cache").exists()


def test_radial_forward_inverse_in_detector_pixels():
    yy, xx = torch.meshgrid(
        torch.arange(-30, 30, 8, dtype=torch.float64),
        torch.arange(2050, 2180, 7, dtype=torch.float64),
        indexing="ij",
    )
    coeff = torch.tensor([[[-3.3, 1.2], [2.7, -1.6]]], dtype=torch.float64)
    diag = torch.full((1, 1, 1, 1), 3000.0, dtype=torch.float64)
    dx, dy = displacement(xx, yy, diag, coeff)
    ix, iy = displacement(xx + dx, yy + dy, diag, coeff, True)
    torch.testing.assert_close(dx, -ix, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(dy, -iy, rtol=1e-10, atol=1e-10)
    assert dx[0, 0].std() > 0.001 and (dx[0, 0] * dx[0, 1] < 0).all()


def test_optics_preserve_flux_and_shaded_finite_pixel_reference():
    y, x = np.mgrid[:180, :180]
    # An oblique two-color edge with a continuous illumination ramp on both sides.
    im = np.stack(
        [2000 + v * x + (x + 0.38 * y > 131) * a for v, a in [(17, 2200), (13, 3800), (8, 1400)]],
        axis=-1,
    ).astype("uint16")
    md = {}
    _raw, _field, _phases, wb, _shot, _read, gt = observe(
        torch.from_numpy(im)[None], torch.Generator().manual_seed(183), metadata=md
    )
    cx, cy = md["subpixel_origin_xy"][0].flatten().tolist()
    sigma = 2 * md["target_sigma"].item()
    camera = md["camera_inverse"][0].numpy()
    ref = (camera @ im.astype("f").reshape(-1, 3).T).reshape(3, 180, 180)
    ref *= md["exposure"].item() / 65535 / wb[0, :, None, None].numpy()
    ref = gaussian_filter(ref, (0, sigma, sigma), mode="nearest", truncate=12 / max(sigma, 0.001))
    ref = ref[:, cy : cy + 128, cx : cx + 128].reshape(3, 64, 2, 64, 2).mean((2, 4))
    np.testing.assert_allclose(gt[0], ref, rtol=2e-5, atol=1e-7)
    assert (gt[0, :, 8, 5:22].diff() > 0).all()
    flat = torch.tensor([0.13, 0.29, 0.71]).view(1, 3, 1, 1).expand(1, 3, 60, 60)
    torch.testing.assert_close(optical_blur(flat, torch.tensor([[1.2, 0.7, 0.5]])), flat)


def test_direct_roi_has_absolute_geometry_and_matches_different_tile_grid():
    torch.manual_seed(15)
    model = DirectCA().eval()
    with torch.no_grad():
        model.output[-1].weight.normal_(0, 0.01)
    raw = torch.rand(243, 315)
    profile = RadialCA((0, 1), (-0.003, -0.002), (0.001, 0.003))
    args = {"profile": profile, "wb": [1.5, 1, 1.7], "shot": 0.0001, "read": 1e-6}
    colors = color_indices("GBRG")
    full, _ = restore_direct(model, raw, colors, **args, tile=128)
    crop, _ = restore_direct(
        model, raw, colors, **args, roi=(115, 99, 113, 89), tile=96, grid_shift=32
    )
    torch.testing.assert_close(full[:, 99:188, 115:228], crop, atol=2e-5, rtol=1e-5)

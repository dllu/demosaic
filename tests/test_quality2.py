import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from demosaic import release_models, restore
from demosaic.lateral_ca import RadialCA
from demosaic.radial_registration import validated_residual
from demosaic.unified_inference import observation_prior


def test_quality2_requires_specific_ema_even_with_override(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMOSAIC_MODEL_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="--checkpoint"):
        release_models.checkpoint_path("quality2")
    weights = tmp_path / "quality2.safetensors"
    weights.write_bytes(b"wrong")
    assert release_models.checkpoint_path("quality2") == weights
    with pytest.raises(ValueError, match="hash mismatch"):
        restore.load_mode("quality2", weights, release_models.mode_digest("quality2"))
    with pytest.raises(ValueError, match="Stage 2"):
        restore.load_mode("quality2", weights, hashlib.sha256(weights.read_bytes()).hexdigest())


def test_quality2_auto_keeps_uninformative_table_and_plain_array_blind(monkeypatch):
    profile = RadialCA((0, 1), (0, 0.001), (0, -0.001))
    monkeypatch.setattr("demosaic.optical_calibration.embedded_field", lambda *_: (profile, "test"))
    raw = torch.full((192, 224), 0.25)
    for camera in (False, True):
        field, info = observation_prior(
            "test", raw, "RGGB", 0, 0, "auto", camera=camera, device="cpu", quality2=True
        )
        assert field == (profile if camera else None)
        assert ("residual_fit" in info) == camera
        assert info["prior"] == ("embedded" if camera else "blind")


def test_validation_rejects_contradictory_color_and_sparse_coverage():
    profile = RadialCA((0, 1), (0, 0), (0, -0.0006))
    folds = np.repeat(np.arange(4), 8)
    radii = np.tile(np.linspace(0.2, 0.95, 8), 4)
    consistent = [(r, 0.8 * r, 1) for r in radii]
    biased = [(r, (-1) ** q * r, 1) for r, q in zip(radii, folds, strict=True)]
    result, info = validated_residual(profile, [consistent, biased], [folds, folds], 1200)
    assert info["rejected_channels"] == ["blue"]
    assert info["spatial_validation"]["red"]["tested"] == len(folds)
    assert result.red[-1] * 1200 == pytest.approx(0.8, abs=0.03)
    np.testing.assert_allclose(result.blue, np.interp(result.radii, profile.radii, profile.blue))
    # Insufficient independent coverage, including many patches straddling the axes.
    for groups in (folds % 2, np.where(folds < 2, -1, folds)):
        assert validated_residual(profile, [consistent, []], [groups, []], 1200)[0] is profile


def test_known_radial_shift_is_recovered_from_bayer_samples():
    from scipy.ndimage import gaussian_filter, map_coordinates

    rng = np.random.default_rng(731)
    shape = (448, 512)
    image = 0.3 + gaussian_filter(rng.normal(size=shape).astype("f"), 1.6)
    truth = RadialCA((0, 1), (0.003, 0.003), (-0.002, -0.002))
    yy, xx = np.indices(shape)
    raw = image.copy()
    for phase, channel in enumerate((0, 2)):
        dx, dy = truth.offset(xx, yy, shape, channel, inverse=True)
        shifted = map_coordinates(image, (yy + dy, xx + dx), order=1, mode="nearest")
        raw[phase::2, phase::2] = shifted[phase::2, phase::2]
    field, info = observation_prior(
        "test", raw, "RGGB", 2e-5, 1e-8, "validated", camera=False, device="cpu"
    )
    assert info["residual_fit"]["rejected_channels"] == []
    assert field.red[-1] == pytest.approx(truth.red[-1], abs=0.0006)
    assert field.blue[-1] == pytest.approx(truth.blue[-1], abs=0.0006)


def test_sensor_fit_matches_training_tail_and_leaves_real_dark_lines_intact(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from sensor_tail_training import fit_read_likelihood

    from demosaic.read_likelihood import ReadLikelihood
    from demosaic.unified_inference import QUALITY2_READ_TAIL

    calibration = root / "docs/results/unified-native-sensor-v10/training-tail-calibration.json"
    fitted = fit_read_likelihood(json.loads(calibration.read_text()))
    assert QUALITY2_READ_TAIL == pytest.approx(vars(fitted))
    raw = torch.full((1, 4, 12, 12), 0.02)
    raw[..., 5] = 0
    raw[:, 1, 7, 7] = -0.02
    model = ReadLikelihood(**QUALITY2_READ_TAIL)
    assert torch.equal(raw, model.marginalize(raw, 0.0))
    clean = model.marginalize(raw, 4e-6)
    assert torch.equal(clean[raw >= 0], raw[raw >= 0])
    assert clean[0, 1, 7, 7] == pytest.approx(0.02)


def test_clipped_light_repair_is_explicit_for_quality2():
    parser = restore.parser()
    argv = ["infer", "a.raf", "b.tiff", "--mode", "quality2"]
    assert not parser.parse_args(argv).clipped_lights
    assert parser.parse_args([*argv, "--clipped-lights"]).clipped_lights
    with pytest.raises(ValueError, match="--clipped-lights requires"):
        restore.restore(
            parser.parse_args(
                ["infer", "a.raf", "b.tiff", "--mode", "direct-ca", "--clipped-lights"]
            )
        )


def test_editable_install_finds_project_cache_without_changing_user_overrides(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("DEMOSAIC_MODEL_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(
        release_models, "__file__", str(tmp_path / "src/demosaic/release_models.py")
    )
    local = tmp_path / ".cache/demosaic/models/quality2.safetensors"
    local.parent.mkdir(parents=True)
    local.touch()
    assert release_models.default_mode() == "quality2"
    assert release_models.checkpoint_path("quality2") == local
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty"))
    assert release_models.default_mode() == "fast"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setattr(
        release_models, "__file__", str(tmp_path / "site-packages/demosaic/release_models.py")
    )
    assert release_models.default_mode() == "fast"

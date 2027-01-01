"""Exercise actual checkpoints locally and synthetic inference on a GPU."""

import json
from pathlib import Path

import pytest
import torch

from mrf_unroll import Protocol, recon
from mrf_unroll._core.denoiser import UnrolledModel
from mrf_unroll.models import ASSETS, load_model

ARCHITECTURES = json.loads(Path(__file__).with_name("architectures.json").read_text())


def architecture(name):
    return dict(
        **ARCHITECTURES["settings"][name],
        unet=dict(ARCHITECTURES["unet"], base_channels=int(name[-2:])),
    )


@pytest.mark.parametrize("name", sorted(ARCHITECTURES["settings"]))
def test_checkpoint_architecture_without_downloads(name):
    config = architecture(name)
    model = UnrolledModel(config)
    model.step_sizes.fill_(0.01)
    with torch.device("meta"):
        target = UnrolledModel(config)
    target.load_state_dict(model.state_dict(), strict=True, assign=True)
    with torch.no_grad():
        x = torch.randn(5, 16, 16, 16, dtype=torch.complex64)
        y = target.denoiser(x, torch.tensor([5]))
    assert x.shape == y.shape and torch.isfinite(y).all()


MODELS = Path(__file__).resolve().parents[1] / "release/models"


@pytest.mark.parametrize(
    "name", sorted(json.loads((ASSETS / "models.json").read_text()))
)
def test_release_checkpoint(name):
    if not (MODELS / f"{name}.pt").is_file():
        pytest.skip("Release downloads are optional")
    from mrf_unroll.protocol import protocol_names

    protocol = next(
        p
        for n in protocol_names()
        if (p := Protocol.load(n, width=int(name[-2:]))).model == name
    )
    model, arch = load_model(protocol, MODELS, "cpu")
    assert arch == architecture(name)
    assert arch["unet"]["base_channels"] == int(name[-2:])
    assert torch.isfinite(model.step_sizes).all()
    with torch.no_grad():
        x = torch.randn(5, 16, 16, 16, dtype=torch.complex64)
        y = model.denoiser(x, torch.tensor([5]))
    assert x.shape == y.shape and torch.isfinite(y).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    "name",
    ["siemens-1mm", "ge-1mm", "siemens-075mm-r4", "siemens-075mm-r6", "siemens-05mm"],
)
def test_synthetic_reconstruction(monkeypatch, name, tmp_path):
    import numpy as np

    from mrf_unroll import fit_maps

    mrfit = pytest.importorskip("mrfit")
    pytest.importorskip("antstorch.bspline_flows")
    transmit = []
    match = mrfit.Matcher.match

    def record_transmit(self, coefficients, **kwargs):
        transmit.append(kwargs["b1"].clone())
        return match(self, coefficients, **kwargs)

    monkeypatch.setattr(mrfit.Matcher, "match", record_transmit)
    # Retain the real 500-TR basis, iGROG calibration, DCF and all five updates.
    torch.manual_seed(42)
    arch = dict(
        unet=dict(
            base_channels=4,
            groups=2,
            num_layers=2,
            feature_multiplier=2,
            bottleneck_factor=2,
            attn_num_blocks=0,
        )
    )
    model = UnrolledModel(arch).eval()
    model.step_sizes.fill_(0.01)
    monkeypatch.setattr(recon, "load_model", lambda *args: (model, arch))
    n = 32
    coils = torch.randn(n, n, n, 2, dtype=torch.complex64)
    coils /= coils.norm(dim=-1, keepdim=True)
    raw = torch.randn(2, 64, 1, 500, dtype=torch.complex64)
    direction = torch.nn.functional.normalize(torch.randn(3, 1, 1, 500), dim=0)
    coords = direction * torch.linspace(-0.45, 0.45, 64)[None, :, None, None]

    b1 = tmp_path / "b1.npy"
    np.save(b1, np.linspace(0.7, 1.1, n**3, dtype=np.float32).reshape(n, n, n))
    b0 = torch.linspace(-140, 140, n**3).reshape(n, n, n)

    def run():
        result = recon.reconstruct(
            raw,
            coils,
            trajectory=coords,
            protocol=name,
            b0=b0,
            b1=b1,
            maps=True,
            dcf="compute",
            compile=False,
            seed=42,
        )
        assert result.coefficients.shape == (5, n, n, n)
        assert torch.isfinite(result.coefficients).all()
        assert result.info["inputs"]["acceleration"] == (
            48 if name.endswith("-1mm") else 72
        )
        assert result.info["inputs"]["coils_used"] == 2
        assert set(result.info) == {
            "inputs",
            "protocol",
            "performance",
            "processing",
            "versions",
        }
        assert (
            result.info["versions"]["mrf_unroll"] and result.info["versions"]["igrog"]
        )
        assert result.info["processing"]["b1_pulse_response_applied"]
        refit = fit_maps(result.coefficients, b1, b0=b0, protocol=name)
        for field in ("t1", "t2"):
            torch.testing.assert_close(
                getattr(refit, field), getattr(result.maps, field)
            )
        # N4 reductions vary locally on the GPU. Check the whole PD volume
        # to 0.1% relative error and the input to both fits exactly.
        assert (refit.pd - result.maps.pd).norm() < 1e-3 * result.maps.pd.norm()
        torch.testing.assert_close(transmit[-2], transmit[-1], rtol=0, atol=0)
        return result.coefficients

    first = run()
    if name != "siemens-1mm":
        return
    second = run()
    # GPU reductions can vary between runs even with fixed random streams.
    assert (first - second).norm() < 0.01 * first.norm()

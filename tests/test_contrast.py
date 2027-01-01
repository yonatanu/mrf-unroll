import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mrf_unroll.contrast import CONTRASTS, _readouts, parameters, synthesize


def test_inversion_recovery_precision_near_null():
    tissue_maps = {
        "t1": torch.tensor([1000.0]),
        "t2": torch.tensor([80.0]),
        "pd": torch.ones(1),
    }
    double_maps = {key: value.double() for key, value in tissue_maps.items()}
    settings = dict(ti=693.15, tr=15000, te=10)
    ref = synthesize(double_maps, "psir", field_strength=3, **settings)
    actual = synthesize(tissue_maps, "psir", field_strength=3, **settings)
    torch.testing.assert_close(actual, ref.float(), rtol=1e-6, atol=1e-12)


def tissue(t1, t2=80.0, pd=0.8):
    return dict(t1=torch.tensor(t1, dtype=torch.float64), t2=t2, pd=pd)


@pytest.mark.parametrize("name", CONTRASTS[:-2])
def test_spin_recovery_from_pulses(name):
    # Start immediately after the previous excitation with zero longitudinal M.
    p = parameters(name)
    for t1 in (250, 800, 1600, 4000):
        m, elapsed = 0, 0
        for delay in ("first_ti", "ti"):
            if delay in p:
                event = p["tr"] - p[delay]
                m = -(1 + (m - 1) * math.exp(-(event - elapsed) / t1))
                elapsed = event
        m = 1 + (m - 1) * math.exp(-(p["tr"] - elapsed) / t1)
        expected = 0.8 * m * math.exp(-p["te"] / 80)
        actual = synthesize(tissue(t1), name, field_strength=3)
        assert actual.item() == pytest.approx(
            expected if name == "psir" else abs(expected)
        )


@pytest.mark.parametrize("field,tr,te", [(3, 4500, 80), (7, 3900, 61)])
def test_t2w_timing_and_order(field, tr, te):
    assert parameters("t2w", field) == dict(tr=tr, te=te)
    wm, gm, csf = [tissue(t1, t2) for t1, t2 in [(1100, 45), (1700, 70), (3000, 600)]]
    values = [synthesize(m, "t2w", field_strength=field) for m in (wm, gm, csf)]
    assert 0 < values[0] < values[1] < values[2]
    expected = 0.8 * (1 - math.exp(-tr / 1100)) * math.exp(-te / 45)
    assert values[0].item() == pytest.approx(expected)
    original = synthesize(wm, "t2w", field_strength=field, tr=4500, te=100)
    expected = 0.8 * (1 - math.exp(-4500 / 1100)) * math.exp(-100 / 45)
    assert original.item() == pytest.approx(expected)


def test_prepared_flair():
    p = parameters("flair", 7)
    assert p == dict(tr=8000, te=61, ti=1442, t2_prep=200)
    for t1, t2 in [(1000, 45), (1700, 70), (2800, 700)]:
        m = 1 - math.exp(-(8000 - 1442 - 200) / t1)
        m *= math.exp(-200 / t2)
        m = -m
        m = 1 + (m - 1) * math.exp(-1442 / t1)
        y = synthesize(tissue(t1, t2), "flair", field_strength=7)
        assert y.item() == pytest.approx(0.8 * abs(m) * math.exp(-61 / t2))
    fluid = tissue(2800, 700)
    assert synthesize(fluid, "flair", field_strength=7) < 0.0002
    plain = synthesize(fluid, "flair", field_strength=7, t2_prep=0)
    assert plain > 0.05
    with pytest.raises(ValueError, match="preparation"):
        synthesize(fluid, "flair", field_strength=7, t2_prep=6500)


def test_inversion_targets():
    for field, target in [(3, 303), (7, 433)]:
        assert synthesize(tissue(target), "stir", field_strength=field) < 0.001
    wm, gm, csf = [
        synthesize(tissue(t, u), "dir", field_strength=7)
        for t, u in [(1000, 45), (1700, 70), (2800, 700)]
    ]
    assert max(wm, csf) < 0.001 < gm


def test_nulls_and_polarity():
    for name, target in [("stir", 350), ("flair", 4000), ("t1flair", 4000)]:
        tr = parameters(name)["tr"]
        ti = target * math.log(2 / (1 + math.exp(-tr / target)))
        assert synthesize(tissue(target), name, field_strength=3, ti=ti).abs() < 1e-12
    assert (
        synthesize(tissue(350), "psir", field_strength=3)
        > 0
        > synthesize(tissue(1300), "psir", field_strength=3)
    )


def pulse_train(t1, tr, ti, flip, spacing, shots, before, efficiency):
    # Independent reference. Repeat whole cycles and excite every GRE line.
    m = 1
    decay = math.exp(-spacing / t1)
    for _ in range(60):
        m *= -efficiency
        signals, end = [], 0
        for center, degrees in zip(ti, flip):
            alpha = math.radians(degrees)
            gap = center - before * spacing - end
            m = 1 + (m - 1) * math.exp(-gap / t1)
            for i in range(shots):
                if i == before:
                    signals.append(m * math.sin(alpha))
                m = 1 + (m * math.cos(alpha) - 1) * decay
            end = center + (shots - before) * spacing
        m = 1 + (m - 1) * math.exp(-(tr - end) / t1)
    return signals


@pytest.mark.parametrize("field", [3, 7])
@pytest.mark.parametrize("name", ["mprage", "mp2rage"])
def test_signed_centers_and_combination(name, field):
    settings = parameters(name, field)
    settings.pop("pd_threshold", None)
    for t1 in (100, 850, 1300, 2500, 5000):
        maps = tissue(t1)
        ref = pulse_train(t1, **settings)
        signed = _readouts(maps["t1"], **settings)
        assert [s.item() for s in signed] == pytest.approx(ref, abs=1e-12)
        if name == "mprage":
            expected = abs(ref[0]) * maps["pd"]
        else:
            a, b = ref
            expected = a * b / (a * a + b * b)
        result = synthesize(maps, name, field_strength=field)
        assert result.item() == pytest.approx(expected, abs=1e-8)
        single = synthesize(dict(maps, t1=float(t1)), name, field_strength=field)
        assert single.item() == pytest.approx(expected, abs=5e-8)


def test_uni_keeps_sign_and_cancels_pd_and_t2():
    assert synthesize(dict(t1=4000, pd=1), "mp2rage", field_strength=3) < 0
    air = tissue(800, pd=0.01)
    assert synthesize(air, "mp2rage", field_strength=3) == 0
    assert synthesize(air, "mp2rage", field_strength=3, pd_threshold=0) > 0
    assert synthesize(tissue(800), "mp2rage", field_strength=3) == synthesize(
        tissue(800, 10, 0.1), "mp2rage", field_strength=3
    )


@pytest.mark.parametrize("name", CONTRASTS)
def test_strided_background_and_gradient(name):
    t1 = torch.tensor([0, -5, float("nan"), 800, 900, 1000.0], requires_grad=True)
    maps = dict(
        t1=t1, t2=torch.ones_like(t1) * 80, pd=torch.tensor([1, 1, 1, 0, 1, 1.0])
    )
    y = synthesize(maps, name, field_strength=3)
    assert torch.isfinite(y).all() and y[:4].count_nonzero() == 0
    y.sum().backward()
    assert t1.grad.isfinite().all() and t1.grad[-1] != 0
    sliced = {k: v[::2] for k, v in maps.items()}
    torch.testing.assert_close(synthesize(sliced, name, field_strength=3), y[::2])


def test_reject_invalid_settings():
    for name, kwargs in [
        ("fake", {}),
        ("dir", dict(first_ti=210)),
        ("flair", dict(ti=15000)),
        ("stir", dict(te=-5)),
        ("mprage", dict(shots=-1)),
        ("mp2rage", dict(ti=(900, 950))),
        ("mp2rage", dict(flip=7)),
        ("mprage", dict(field_strength=5)),
        ("t1w", dict(ti=100)),
    ]:
        with pytest.raises(ValueError):
            kwargs.setdefault("field_strength", 3)
            synthesize(tissue(1000), name, **kwargs)
    with pytest.raises(ValueError, match="shape"):
        synthesize(tissue([800, 900]), "t1w", field_strength=3)


@pytest.mark.parametrize("archive", [False, True])
def test_contrast_cli(tmp_path, monkeypatch, archive):
    from mrf_unroll import Reconstruction, cli
    from mrf_unroll.archives import pipeline

    def recon(**kwargs):
        assert kwargs["contrast"] == ["flair", "mp2rage", "t1w"]
        maps = SimpleNamespace(
            t1=torch.tensor([950.0, 1400.0, 4200.0, 300.0]),
            t2=torch.tensor([70.0, 95.0, 700.0, 80.0]),
            pd=torch.tensor([0.65, 0.72, 0.8, 0.01]),
        )
        images = {k: synthesize(maps, k, field_strength=3) for k in kwargs["contrast"]}
        return Reconstruction(
            torch.zeros(1),
            maps,
            {"processing": {}, "performance": {"seconds": {}}},
            images,
        )

    if archive:
        monkeypatch.setattr(pipeline, "reconstruct_archive", recon)
        args = ["archive-recon", "scan.dat", "--protocol", "siemens-1mm"]
    else:
        monkeypatch.setattr(cli, "reconstruct", recon)
        args = ["recon", "--protocol", "siemens-1mm", "--sens", "s", "--kspace", "k"]

    out = tmp_path / "scan"
    args += ["--out", str(out), "--contrast", "FLAIR", "mp2rage", "--contrast", "t1w"]
    monkeypatch.setattr(sys, "argv", ["mrf-unroll", *args])
    cli.main()
    assert {p.stem for p in out.glob("*.npy")} == {
        "t1",
        "t2",
        "pd",
        "coefficients",
        "t1w",
        "flair",
        "mp2rage",
    }
    data = {k: np.load(out / f"{k}.npy") for k in ("t1", "t2", "pd")}
    np.testing.assert_array_equal(data["t1"], [950.0, 1400.0, 4200.0, 300.0])
    windows = json.loads((out / "run.json").read_text())["processing"][
        "contrast_windows"
    ]
    for name in ("t1w", "flair", "mp2rage"):
        raw = synthesize(data, name, field_strength=3).numpy()
        low, high = np.percentile(raw[:3], [0.25, 99.75])
        if name != "mp2rage":
            low = 0
        assert windows[name] == pytest.approx([low, high])
        expected = np.clip((raw - low) / (high - low), 0, 1)
        if name == "mp2rage":
            expected[-1] = 0
        saved = np.load(out / f"{name}.npy")
        assert saved.dtype == np.float32
        np.testing.assert_allclose(saved, expected, atol=1e-7)


def test_bad_contrast_fails_before_reconstruction():
    from mrf_unroll import reconstruct

    with pytest.raises(ValueError, match="Unknown contrast"):
        reconstruct(None, None, protocol="siemens-1mm", contrast=["t1w", "bad"])


@pytest.mark.parametrize(
    "scanner", ["siemens-075mm-r4", "siemens-05mm", "ge-1mm", "siemens-1mm"]
)
def test_correct_pd_by_default(monkeypatch, scanner):
    from mrf_unroll import maps

    class Matcher:
        def __init__(self, *args, **kwargs):
            pass

        def match(self, coefficients, *, b1, correct_pd, shrink_factor):
            return correct_pd, shrink_factor

    monkeypatch.setattr(maps, "_map_matcher", lambda: Matcher)
    assert maps.fit_maps(torch.ones(5, 1), protocol=scanner, device="cpu") == (True, 3)

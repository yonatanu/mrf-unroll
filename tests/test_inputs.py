import warnings

import h5py
import numpy as np
import pytest
import torch
from scipy.io import savemat

from mrf_unroll import Protocol
from mrf_unroll.io import read_array
from mrf_unroll.maps import _map_matcher, _read_b1
from mrf_unroll.models import model_info
from mrf_unroll.recon import _check_acceleration, _read_scan


@pytest.mark.parametrize(
    "kind", ["numpy", "torch", "npy", "npz", "pt", "mat", "v73", "cfl", "ra"]
)
def test_array_order_and_singleton_groups(tmp_path, kind):
    array = (np.arange(80).reshape(2, 5, 1, 8) * (1 + 2j)).astype(np.complex64)
    path = tmp_path / ("scan." + kind)
    if kind == "numpy":
        source = array
    elif kind == "torch":
        source = torch.from_numpy(array)
    else:
        source = path
        if kind == "npy":
            np.save(path, array)
        elif kind == "npz":
            np.savez(path, raw=array)
        elif kind == "pt":
            torch.save({"raw": torch.from_numpy(array)}, path)
        elif kind == "mat":
            savemat(path, {"raw": array})
        elif kind == "v73":
            source = path.with_suffix(".mat")
            compound = np.empty(array.shape, dtype=[("real", "f4"), ("imag", "f4")])
            compound["real"], compound["imag"] = array.real, array.imag
            with h5py.File(source, "w") as file:
                file["raw"] = compound.T
        elif kind == "ra":
            from struct import pack

            with path.open("wb") as file:
                file.write(
                    pack(
                        "<10Q",
                        0x7961727261776172,
                        0,
                        4,
                        8,
                        array.nbytes,
                        4,
                        *array.shape,
                    )
                )
                array.T.tofile(file)
        else:
            path.with_suffix(".hdr").write_text("# Dimensions\n2 5 1 8 1 1\n")
            array.T.tofile(path)
    torch.testing.assert_close(read_array(source, "raw"), torch.from_numpy(array))


@pytest.mark.parametrize(
    "name,coils",
    [
        ("siemens-1mm", 12),
        ("siemens-075mm-r4", 12),
        ("siemens-075mm-r6", 12),
        ("siemens-05mm", 6),
    ],
)
def test_protocol_reconstruction_coils(name, coils):
    assert Protocol.load(name).reconstruction_coils == coils


def test_custom_protocol(tmp_path):
    protocol = Protocol.load("siemens-05mm").with_settings(
        discard_readout=3, dwell_time_s=3e-6
    )
    path = tmp_path / "custom.yaml"
    protocol.save(path)
    assert Protocol.load(path) == protocol
    with pytest.raises(ValueError):
        protocol.with_settings(discard_readout=-1)


def test_trajectory_trim():
    raw = torch.ones((12, 26, 1, 500), dtype=torch.complex64)
    coords = torch.full((3, 26, 1, 500), 0.25)
    coords[0] += (torch.arange(26) - 10)[:, None, None] / 200
    sens = torch.ones((4, 6, 8, 12), dtype=torch.complex64)
    kspace, trj, coils, field = _read_scan(
        raw, coords, sens, None, Protocol.load("siemens-1mm")
    )
    assert kspace.shape == (12, 500, 1, 16)
    assert coils.shape == (12, 4, 6, 8) and field is None
    torch.testing.assert_close(trj[0, 0, 0], torch.tensor([1.0, 1.5, 2.0]))
    with pytest.warns(UserWarning, match="Using all 3 supplied coils"):
        data, _, maps, _ = _read_scan(
            raw[:3], coords, sens[..., :3], None, Protocol.load("siemens-1mm")
        )
    assert data.shape[0] == maps.shape[0] == 3
    custom = Protocol.load("siemens-075mm-r4").with_settings(groups_per_tr=18)
    with pytest.warns(UserWarning, match="input count of 1"):
        _read_scan(raw, coords, sens, None, custom)


@pytest.mark.parametrize(
    "model, groups, matched",
    [
        ("3t-1mm", 16, 3),
        ("3t-1mm-ch48", 16, 3),
        ("3t-075mm-r4-ch48", 18, 4),
        ("3t-075mm-r6-ch48", 12, 6),
        ("3t-075mm-r4", 18, 4),
        ("3t-075mm-r6", 12, 6),
        ("7t-05mm-r4", 18, 4),
    ],
)
def test_checkpoint_acceleration(model, groups, matched):
    checkpoint = model_info(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _check_acceleration(checkpoint, model, groups) == matched
    with pytest.warns(UserWarning, match=rf"trained at R{matched}.*R{2 * matched}"):
        assert _check_acceleration(checkpoint, model, groups // 2) == 2 * matched


def test_non_native_numpy_byte_order(tmp_path):
    values = np.arange(12, dtype=">f4").reshape(3, 4)[:, ::-1]
    expected = torch.tensor(values.tolist())
    torch.testing.assert_close(read_array(values, "crds"), expected)
    np.save(tmp_path / "crds.npy", values)
    torch.testing.assert_close(read_array(tmp_path / "crds.npy", "crds"), expected)


def test_igrog_requires_distinct_retained_samples():
    p = Protocol.load("siemens-1mm")
    raw = torch.ones(1, 25, 1, 500, dtype=torch.complex64)
    coords = (
        torch.linspace(0, 0.25, 25)[None, :, None, None].expand(3, 25, 1, 500).clone()
    )
    sens = torch.ones(6, 6, 6, 1, dtype=torch.complex64)
    coords[:, 4] = coords[:, 3]
    _read_scan(raw, coords, sens, None, p)
    coords[:, 11, :, 17] = coords[:, 10, :, 17]
    with pytest.raises(ValueError, match="distinct consecutive"):
        _read_scan(raw, coords, sens, None, p)
    with pytest.raises(ValueError, match="13 retained"):
        _read_scan(raw, coords, sens, None, p.with_settings(discard_readout=13))
    with pytest.raises(ValueError, match="segment count"):
        _read_scan(
            raw, coords, sens, torch.zeros(6, 6, 6), p.with_settings(b0_segments=16)
        )


def test_b1_sources_and_validation(tmp_path):
    shape = (4, 6, 8)
    field = np.full(shape, 2.0, dtype=np.float32)
    path = tmp_path / "fields.mat"
    savemat(path, {"B0_map": field, "B1_map": field})
    b1, source = _read_b1(None, path, shape)
    assert source == "b0_mat"
    torch.testing.assert_close(b1, torch.full(shape, 2.0))
    explicit, source = _read_b1(field, path, shape)
    assert source == "supplied"
    torch.testing.assert_close(explicit, torch.from_numpy(field))
    savemat(path, {"B0_map": field})
    assert _read_b1(None, path, shape) == (None, "nominal")
    with pytest.raises(ValueError, match="image grid"):
        _read_b1(field[:, :, 0], None, shape)
    field[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _read_b1(field, None, shape)


def test_maps_missing_extra(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "mrfit", None)
    with pytest.raises(ImportError, match="pip install"):
        _map_matcher()


def test_sparse_checkpoint_and_archive_protocols(tmp_path):
    path = tmp_path / "scan.yaml"
    path.write_text("scanner: siemens-05mm\nmodel: 7t-05mm-r4\n")
    settings = Protocol.load(path)
    assert (
        settings.dwell_time_s,
        settings.reconstruction_coils,
    ) == (2e-6, 6)
    path.write_text(
        "scanner: ge-1mm\nmodel: ge-1mm\n"
        "archive:\n  centering: center_of_mass\n  refinement_iterations: 2\n"
    )
    settings = Protocol.load(path)
    assert (
        settings.archive.centering == "center_of_mass" and settings.dwell_time_s == 4e-6
    )
    assert (
        settings.with_settings(
            archive={"centering": "none"}
        ).archive.refinement_iterations
        == 2
    )


def test_adjoint_sum_precision_setting(tmp_path):
    preset = Protocol.load("siemens-05mm")
    assert preset.double_precision_adjoint_sum is True
    path = tmp_path / "small.yaml"
    path.write_text(
        "scanner: siemens-05mm\nmodel: 7t-05mm-r4\n"
        "double_precision_adjoint_sum: false\n"
    )
    compact = Protocol.load(path)
    assert compact.double_precision_adjoint_sum is False
    with pytest.raises(ValueError, match="double_precision_adjoint_sum"):
        preset.with_settings(double_precision_adjoint_sum="false")


def test_seven_t_export_protocol_keeps_imaging_timing(tmp_path):
    path = tmp_path / "seven_t.yaml"
    path.write_text(
        "model: 7t-05mm-r4\nscanner: siemens-05mm\narchive:\n"
        "  compression_tr: last\n  compression_coils: 12\n"
        "  retrospective_sampling: true\n  calibration_dwell_time_s: 2.5e-6\n"
    )
    protocol = Protocol.load(path)
    assert protocol.dwell_time_s == 2e-6
    assert protocol.archive.calibration_dwell_time_s == 2.5e-6
    assert protocol.archive.compression_tr == "last"
    assert protocol.archive.compression_coils == 12
    assert protocol.sampling_for(72).retained_groups == 18


@pytest.mark.parametrize(
    "scanner", ["siemens-1mm", "ge-1mm", "siemens-075mm-r4", "siemens-05mm"]
)
def test_fitting_pulse_response(monkeypatch, scanner):
    from mrf_unroll import maps

    class Matcher:
        def __init__(self, *args, **kwargs):
            pass

        def match(self, coefficients, b1, **kwargs):
            return b1

    monkeypatch.setattr(maps, "_map_matcher", lambda: Matcher)
    # Test clamping and half-Hz rounding on both sides of the pulse peak.
    below_half = np.nextafter(np.float32(0.5), np.float32(0))
    b0 = torch.tensor(
        [-200, -120, -100, -0.5, -below_half, 0, below_half, 0.5, 100, 120, 200]
    )
    response = torch.tensor(
        [
            0.8648263624,
            0.8648263624,
            0.9042999712,
            0.9999147303,
            0.9999621018,
            0.9999621018,
            0.9999621018,
            0.9999905254,
            0.9114573094,
            0.8731987212,
            0.8731987212,
        ]
    )
    if scanner in ("ge-1mm", "siemens-075mm-r4"):
        response = response.flip(0)
    b1 = torch.linspace(0.65, 1.2, len(b0))
    original = b1.clone()
    coeff = torch.ones(5, len(b0), dtype=torch.complex64)
    actual = maps.fit_maps(coeff, b1, b0=b0, protocol=scanner, device="cpu")
    torch.testing.assert_close(actual, original * response, rtol=1.5e-7, atol=0)
    assert torch.equal(b1, original)
    assert maps.fit_maps(coeff, b1, protocol=scanner).equal(b1)
    assert maps.fit_maps(
        coeff,
        b1,
        b0=b0,
        protocol=Protocol.load("siemens-1mm").with_settings(
            b1_off_resonance_correction=False
        ),
    ).equal(b1)
    assert maps.fit_maps(coeff, b0=b0, protocol=scanner) is None
    with pytest.raises(ValueError, match="B0"):
        maps.fit_maps(coeff, b1, b0=b0[1:], protocol=scanner, device="cpu")
    with pytest.raises(ValueError, match="finite"):
        maps.fit_maps(coeff, b1, b0=b0 * torch.nan, protocol=scanner, device="cpu")


def test_explicit_acquisition_required():
    from mrf_unroll import fit_maps, synthesize
    from mrf_unroll.density import prepare_dcf

    for fn, args in [
        (fit_maps, (None,)),
        (synthesize, (None, "flair")),
        (prepare_dcf, (None, None, None)),
    ]:
        with pytest.raises(TypeError, match="required"):
            fn(*args)


@pytest.mark.parametrize(
    "name", ["3t-1mm", "siemens-075mm", "ge-1mm-ch32", "7t-05mm-r4"]
)
def test_only_protocol_names_or_yaml(name):
    with pytest.raises(ValueError, match="Unknown protocol"):
        Protocol.load(name)


@pytest.mark.parametrize(
    "key",
    [
        "density_exponent",
        "max_eigenvalue",
        "reconstruction_coils",
        "measurement_normalization",
    ],
)
def test_training_constants_cannot_be_overridden(tmp_path, key):
    path = tmp_path / "custom.yaml"
    path.write_text(f"scanner: siemens-1mm\nmodel: 3t-1mm\n{key}: 2\n")
    with pytest.raises(ValueError, match=key):
        Protocol.load(path)

import numpy as np
import pytest

from mrf_unroll import Protocol
from mrf_unroll.archives import sensitivity
from mrf_unroll.archives.tables import PairedReadouts


def test_custom_protocol_inherits_checkpoint_matrix(tmp_path):
    path = tmp_path / "scan.yaml"
    path.write_text(
        "scanner: siemens-075mm\nmodel: 3t-075mm-r4\n"
        "sensitivity:\n  imaging_coil_cg_iterations: 2\n"
    )
    config = Protocol.load(path).sensitivity
    assert config.matrix == (300, 300, 300)
    assert config.imaging_coil_cg_iterations == 2


def test_central_samples_keep_scanner_order():
    config = (
        Protocol.load("siemens-1mm")
        .with_settings(
            sensitivity={
                "matrix": [12, 14, 16],
                "calibration_grid": 8,
                "calib_width": 6,
                "kernel_size": 3,
            }
        )
        .sensitivity
    )
    rng = np.random.default_rng(11)
    trajectory = rng.uniform(-0.5, 0.5, (3, 6, 3, 4)).astype(np.float32)
    imaging = np.arange(2 * 6 * 3 * 4).reshape(2, 6, 3, 4).astype(np.complex64)
    k, y = sensitivity._central_samples(imaging, trajectory, 1, config, np)
    expected_k, expected_y = [], []
    for g in range(3):
        for s in range(1, 6):
            for t in range(4):
                xyz = trajectory[:, s, g, t] * np.array(config.matrix, np.float32)
                if np.abs(xyz).max() <= 4:
                    expected_k.append(xyz)
                    expected_y.append(imaging[:, s, g, t])
    np.testing.assert_array_equal(k, expected_k)
    np.testing.assert_array_equal(y.T, expected_y)


@pytest.mark.parametrize(
    "settings",
    [
        {"imaging_coil_cg_iterations": -1},
        {"power_iter": 0},
        {"crop": 0},
        {"thresh": 1},
        {"calib_width": 31},
        {"matrix": [10, 20]},
        {"cg_ridge": float("nan")},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        Protocol.load("siemens-1mm").with_settings(sensitivity=settings)


@pytest.mark.parametrize("imaging_coil_cg_iterations", [0, 5])
def test_archive_sens(imaging_coil_cg_iterations, monkeypatch):
    pytest.importorskip("mrinufft.extras.smaps")
    # A point at the FOV center is constant in k-space. The first virtual coil
    # is silent and the other two have a known complex sensitivity ratio.
    points = np.stack(np.meshgrid(*(np.arange(-3, 3),) * 3, indexing="ij"))
    trajectory = points.astype(np.float32).reshape(3, 6, 6, 6) / 12
    y = np.broadcast_to(
        np.array([0, 1, 2j], np.complex64)[:, None, None, None], trajectory.shape
    ).copy()
    y[:, 0] = np.nan  # The configured leading sample is discarded.
    imaging = PairedReadouts(y, trajectory, np.ones(y.shape[1:], np.float32))
    protocol = Protocol.load("siemens-1mm").with_settings(
        discard_readout=1,
        sensitivity=dict(
            matrix=[12] * 3,
            calibration_grid=8,
            calib_width=6,
            kernel_size=3,
            dcf_iterations=3,
            imaging_coil_cg_iterations=imaging_coil_cg_iterations,
            crop=0.9,
            decim=2,
        ),
    )
    extract = sensitivity.calibration_acs

    def check_coil_images(images, width):
        assert images.dtype == np.complex128
        return extract(images, width)

    monkeypatch.setattr(sensitivity, "calibration_acs", check_coil_images)
    m, samples = sensitivity.sensitivity_arrays(imaging, protocol, "cpu")
    assert m.shape == (12, 12, 12, 3) and m.dtype == np.complex64
    assert np.isfinite(m).all()
    on = np.linalg.norm(m, axis=-1) > 0.1
    assert on.any()
    np.testing.assert_allclose(np.linalg.norm(m[on], axis=-1), 1, atol=2e-6)
    np.testing.assert_allclose(m[..., 0], 0, atol=2e-6)
    np.testing.assert_allclose(m[..., 2][on], 2j * m[..., 1][on], atol=2e-4)
    assert samples == 5 * 6 * 6
    y.fill(0)
    with pytest.raises(ValueError, match="coil signal"):
        sensitivity.sensitivity_arrays(imaging, protocol, "cpu")


def test_compress_center_and_estimate_sensitivities(monkeypatch):
    """Keep the archive handoff on CPU using a tiny Cartesian point source."""
    from mrf_unroll import protocol as presets
    from mrf_unroll.archives import centering
    from mrf_unroll.archives import tables as trajectory
    from mrf_unroll.archives.reader import ArchiveReadouts

    pytest.importorskip("mrinufft.extras.smaps")
    scanner = "siemens-1mm"
    settings = presets._settings(scanner)
    settings.update(
        discard_readout=0,
        sensitivity=dict(
            matrix=[12] * 3,
            calibration_grid=8,
            calib_width=6,
            kernel_size=3,
            dcf_iterations=3,
            crop=0.9,
            decim=1,
        ),
    )
    monkeypatch.setattr(presets, "_settings", lambda name: settings)
    protocol = Protocol.load(scanner)
    k = np.stack(np.meshgrid(*(np.arange(-3, 3),) * 3, indexing="ij")).astype("f") / 12
    data = np.broadcast_to(
        np.array([1, 2j, 0], np.complex64)[:, None, None, None], k.shape
    )
    # A second point with a different coil response keeps both modes active.
    data = data.copy()
    data[0] += 0.5 * np.exp(4j * np.pi * k[0])
    scan = ArchiveReadouts(
        data,
        data.copy(),
        data[..., 0].copy(),
        dict(
            scanner=scanner,
            slice_position_mm=dict(dSag=0, dCor=0, dTra=0),
        ),
    )
    monkeypatch.setattr(trajectory, "asset_directory", lambda *args: None)

    def tables(scan, role, root):
        trj = {"imaging": k, "navigator": k[:, :, :1], "calibration": k[:, :, :, 0]}[
            role
        ]
        return trj, np.ones(trj.shape[1:], np.float32)

    monkeypatch.setattr(trajectory, "_stream_tables", tables)
    paired = trajectory.pair_readouts(scan, None)
    arrays, basis, center = centering.compress_and_center_arrays(
        paired, protocol.with_settings(archive=dict(compression_coils=2)), "cpu"
    )
    assert center["retained_coil_energy"] == pytest.approx(1.0)
    np.testing.assert_allclose(
        (basis @ arrays["imaging"].reshape(2, -1)), data.reshape(3, -1), atol=1e-5
    )
    paired.imaging.kspace = arrays["imaging"]
    maps, samples = sensitivity.sensitivity_arrays(paired.imaging, protocol, "cpu")
    assert samples == 6**3
    assert maps.shape == (12, 12, 12, 2)
    norm = np.linalg.norm(maps, axis=-1)
    assert np.isfinite(maps).all() and norm.max() > 0.9
    np.testing.assert_allclose(norm[norm > 0.1], 1, atol=1e-5)

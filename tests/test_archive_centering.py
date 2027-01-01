import numpy as np
import pytest

from mrf_unroll import Protocol
from mrf_unroll.archives import centering
from mrf_unroll.archives.tables import PairedArchive, PairedReadouts


def scan_fixture(scanner):
    rng = np.random.default_rng(91)
    streams = {}
    for role, tail in [
        ("imaging", (18, 2, 19)),
        ("navigator", (14, 2, 2)),
        ("calibration", (5, 4)),
    ]:
        shape = (3, *tail)
        y = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
        k = rng.uniform(-0.5, 0.5, shape).astype(np.float32)
        streams[role] = PairedReadouts(y, k, np.ones(tail, np.float32))
    return PairedArchive(
        **streams,
        metadata=dict(
            scanner=scanner, slice_position_mm={"dSag": 1.5, "dCor": -2.25, "dTra": 3}
        ),
    )


@pytest.mark.parametrize(
    "scanner,mode,expected",
    [
        ("siemens-1mm", None, [-1.5, -2.25, 3]),
        ("siemens-1mm", "none", [0, 0, 0]),
        ("siemens-075mm", None, [-1.5, -2.25, 3]),
        ("siemens-075mm", "center_of_mass", [3.0, -1.5, 0.75]),
        ("siemens-05mm", None, [-1.5, -2.25, 3]),
        ("ge-1mm", "header", [0, 0, 0]),
        ("ge-1mm", None, [16, -8, 4]),
    ],
)
def test_center_archive(scanner, mode, expected, monkeypatch):
    scan = scan_fixture(scanner)
    calls = []

    def fake_preview(data, *args):
        calls.append(data.shape)
        return np.array([4, -2, 1])

    monkeypatch.setattr(centering, "image_shift", fake_preview)
    p = Protocol.load("siemens-075mm-r4" if scanner == "siemens-075mm" else scanner)
    p = p.with_settings(
        archive=dict(centering=mode or p.archive.centering, compression_coils=2)
    )
    arrays, basis, rec = centering.compress_and_center_arrays(scan, p, "cpu")
    assert rec["shift_mm"] == expected
    assert calls == (
        [(3, 5, 1, 1) if scanner == "ge-1mm" else (2, 18, 2, 19)]
        if p.archive.centering == "center_of_mass"
        else []
    )
    last = scanner == "siemens-05mm"
    train = scan.imaging.kspace[..., -1] if last else scan.imaging.kspace
    direct, _, _ = np.linalg.svd(train.reshape(3, -1), full_matrices=False)
    ref = direct[:, :2]
    np.testing.assert_allclose(basis @ basis.conj().T, ref @ ref.conj().T, atol=2e-5)
    voxel = 0.75 if scanner == "siemens-075mm" else 1.0
    spacing = (0.5, 2.5, 3.2) if last else (voxel, 4, 4)
    for role, res in zip(("imaging", "navigator", "calibration"), spacing):
        stream = getattr(scan, role)
        y = np.einsum("cv,c...->v...", basis.conj(), stream.kspace)
        phase = np.einsum("i,i...->...", expected, stream.trajectory)
        shifted = y * np.exp(-2j * np.pi * phase / res)
        np.testing.assert_allclose(arrays[role], shifted, atol=1e-5)


def test_compression_rank_above_physical_coils():
    scan = scan_fixture("siemens-1mm")
    with pytest.warns(UserWarning, match="Requested 12 virtual coils from 3"):
        arrays, basis, center = centering.compress_and_center_arrays(
            scan,
            Protocol.load("siemens-1mm").with_settings(archive=dict(centering="none")),
            "cpu",
        )
    assert basis.shape == (3, 3)
    assert center["retained_coil_energy"] == pytest.approx(1.0)
    for role, compressed in arrays.items():
        # Keeping all modes makes the projection invertible by U.
        restored = np.tensordot(basis, compressed, axes=1)
        np.testing.assert_allclose(restored, getattr(scan, role).kspace, atol=1e-6)
    with pytest.raises(ValueError, match="positive"):
        Protocol.load("siemens-1mm").with_settings(archive=dict(compression_coils=0))


def test_centroid_convention():
    image = np.zeros((8, 10, 12), np.float32)
    image[1, 5, 7] = 3
    image[3, 2, 4] = 1
    np.testing.assert_allclose(centering.centroid_shift(image), [1.5, -0.25, -1.25])
    with pytest.raises(ValueError, match="signal"):
        centering.centroid_shift(np.zeros_like(image))


@pytest.mark.parametrize("discard", [0, 4, 10])
def test_sigpy_point_offset(discard):
    # Two unequal coil amplitudes, two disjoint sets of Cartesian frequencies.
    n = 32
    freq = (np.indices((n, n, n)).reshape(3, -1) - n // 2) / n
    pos = np.array([2, -2, 1])
    envelope = np.exp(-np.sum(freq**2, axis=0) / (2 * 0.10**2))
    signal = (envelope * np.exp(-2j * np.pi * (pos @ freq))).reshape(-1, 2, 1)
    coords = np.pad(
        freq.reshape(3, -1, 2, 1), ((0, 0), (discard, 0), (0, 0), (0, 0))
    ).astype(np.float32)
    y = np.pad(
        np.stack([signal, 1j * 2 * signal]), ((0, 0), (discard, 0), (0, 0), (0, 0))
    ).astype(np.complex64)
    y[:, :discard] = 1e6
    dcf = np.linspace(1, 2, y.shape[1], dtype=np.float32)[:, None, None] * np.ones(
        y.shape[1:], np.float32
    )
    y /= dcf
    shift = centering.image_shift(y, coords, dcf, np, matrix=n, discard=discard)
    np.testing.assert_allclose(shift, -pos - 1, atol=0.12)


def test_center_off_axis_ball():
    n = 16
    # The archive convention targets voxel 8 in one-based coordinates (index 7).
    xyz = np.indices((n, n, n))
    centered_ball = np.sum((xyz - 7) ** 2, axis=0) <= 2**2
    offset_mm = np.array([3, -2, 1])
    displaced = np.roll(centered_ball, offset_mm, axis=(0, 1, 2))

    # One coil on a fully sampled 1 mm Cartesian grid. Use an independent FFT
    # to synthesize the measurements and to reconstruct the corrected image.
    signal = np.fft.fftn(np.fft.ifftshift(displaced)).astype(np.complex64)
    data = signal.reshape(1, n, n, n)
    freq = np.fft.fftfreq(n)
    trajectory = np.array(np.meshgrid(freq, freq, freq, indexing="ij"), np.float32)
    dcf = np.ones(signal.shape, np.float32)

    shift_mm = centering.image_shift(data, trajectory, dcf, np, matrix=n, discard=0)
    np.testing.assert_allclose(shift_mm, -offset_mm, atol=0.1)
    centering.shift_kspace(data, trajectory, shift_mm, resolution_mm=1.0)
    corrected = np.abs(np.fft.fftshift(np.fft.ifftn(data[0])))
    np.testing.assert_array_equal(corrected > 0.5, centered_ball)


def test_coil_energies_use_double_precision_within_each_block():
    rng = np.random.default_rng(811)
    x = rng.standard_normal((6, 1024, 17, 2)).astype("f").view("F")[..., 0]
    basis, energy = centering.coil_compression_basis(x, 3)
    ref = x.reshape(6, -1).astype("D")
    expected = np.linalg.eigvalsh(ref @ ref.conj().T)[::-1]
    assert basis.dtype == np.complex64
    np.testing.assert_allclose(energy, expected, rtol=1e-12)


def test_centroid_precision():
    rng = np.random.default_rng(121)
    image = rng.lognormal(1, 3, (45, 41, 43)).astype(np.float32)
    mesh = np.indices(image.shape, dtype=np.float64) + 1
    center = (mesh * image).sum(axis=(1, 2, 3)) / image.sum(dtype=np.float64)
    np.testing.assert_allclose(
        centering.centroid_shift(image), np.array(image.shape) / 2 - center, atol=1e-11
    )


def test_empty_optional_streams_and_failed_estimate(tmp_path, monkeypatch):
    scan = scan_fixture("siemens-1mm")
    for stream in (scan.navigator, scan.calibration):
        stream.kspace = stream.kspace[..., :0]
        stream.trajectory = stream.trajectory[..., :0]
        stream.dcf = stream.dcf[..., :0]
    p = Protocol.load("siemens-1mm").with_settings(
        archive=dict(centering="none", compression_coils=1)
    )
    arrays, _, _ = centering.compress_and_center_arrays(scan, p, "cpu")
    assert arrays["calibration"].shape == (1, 5, 0)
    assert arrays["navigator"].shape == (1, 14, 2, 0)
    scan.imaging.kspace[:] = 0
    with pytest.raises(ValueError, match="signal"):
        centering.compress_and_center_arrays(scan, p, "cpu")

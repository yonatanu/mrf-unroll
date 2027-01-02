import numpy as np
import pytest

from mrf_unroll import Protocol
from mrf_unroll.archives import fields
from mrf_unroll.archives.tables import PairedReadouts
from mrf_unroll.scanners import scanner_info


@pytest.mark.parametrize("grid_voxel_mm", [4.0, 3.2, 1.0])
def test_field_sigpy_adjoint_against_direct_fourier_sum(monkeypatch, grid_voxel_mm):
    # Off-grid asymmetric coordinates and different weights at each echo
    # expose axis, stride, sign, DCF and coil conjugation mistakes.
    grid = 8
    rng = np.random.default_rng(17)
    samples, arms, coils = 7, 3, 2
    shape = (coils, samples, arms * 4)
    data = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    coords = rng.uniform(-0.45, 0.45, (3, samples, arms)).astype(np.float32)
    weights = rng.uniform(0.2, 1, (samples, arms * 4)).astype(np.float32)
    coil_vector = np.array([1, 2j], np.complex64) / np.sqrt(5)
    sens = np.broadcast_to(coil_vector[:, None, None, None], (coils, grid, grid, grid))
    monkeypatch.setitem(fields.FIELD_ESPIRIT, "calib_width", grid)
    positions = np.indices((grid,) * 3).reshape(3, -1) - grid // 2
    kernel = (
        np.exp(
            2j
            * np.pi
            * np.einsum("dsa,dv->sav", coords / 4.0, positions * grid_voxel_mm)
        )
        / grid**1.5
    )
    weighted = (data * weights).reshape(coils, samples, arms, 4)
    expected = np.einsum("csae,sav->ecv", weighted, kernel)

    adjoint = fields.sp.nufft_adjoint

    def check_adjoint(samples, coords, oshape):
        assert samples.dtype == np.complex128
        return adjoint(samples, coords, oshape=oshape)

    monkeypatch.setattr(fields.sp, "nufft_adjoint", check_adjoint)

    def receive(acs, xp, **settings):
        assert acs.dtype == np.complex64
        pooled = expected.sum(axis=0).reshape(coils, grid, grid, grid)
        axes = (1, 2, 3)
        target = np.fft.fftshift(
            np.fft.fftn(np.fft.ifftshift(pooled, axes=axes), axes=axes, norm="ortho"),
            axes=axes,
        )
        assert np.linalg.norm(acs - target) / np.linalg.norm(target) < 0.01
        return sens

    monkeypatch.setattr(fields, "estimate_espirit", receive)
    dwell = 5e-6
    freq, images = fields._contrast_images(
        data,
        coords.repeat(4, axis=-1) * (grid_voxel_mm / 4.0),
        weights,
        dwell,
        1,
        0,
        np,
        grid,
    )
    for frequency, image in zip(freq, images):
        phase = np.exp(2j * np.pi * frequency * np.arange(samples) * dwell)
        target = np.einsum(
            "csae,sav,s,c->ev", weighted, kernel, phase, coil_vector.conj()
        )
        assert (
            np.linalg.norm(image.reshape(4, -1) - target) / np.linalg.norm(target)
            < 0.01
        )


def test_cg_weights_shared_trajectory_echoes_once(monkeypatch):
    grid = 6
    rng = np.random.default_rng(31)
    coords = rng.uniform(-3, 3, (11, 17, 3)).astype(np.float32)
    weights = rng.uniform(0.1, 1, (4, 11, 17)).astype(np.float32)
    y = (rng.normal(size=(4, 2, 11, 17)) + 1j * rng.normal(size=(4, 2, 11, 17))).astype(
        np.complex64
    )
    pooled = fields.sp.nufft_adjoint(
        weights[:, None] * y, coords, oshape=(4, 2, grid, grid, grid)
    ).sum(axis=0)
    monkeypatch.setitem(fields.FIELD_ESPIRIT, "calib_width", grid)
    monkeypatch.setattr(fields, "estimate_espirit", lambda acs, xp, **kw: acs)
    estimated = fields._receive_maps(pooled, coords, weights.sum(axis=0), 5)
    # Explicitly repeat the coordinates, one copy for each acquired echo.
    repeated = np.tile(coords.reshape(-1, 3), (4, 1))
    w = weights.ravel() / weights.sum(axis=0).max()
    data = y.transpose(1, 0, 2, 3).reshape(2, -1)
    rhs = fields.sp.nufft_adjoint(w * data, repeated, oshape=pooled.shape)

    def normal(image):
        samples = w * fields.sp.nufft(image, repeated)
        adjoint = fields.sp.nufft_adjoint(samples, repeated, oshape=image.shape)
        return adjoint + fields.COIL_CG_RIDGE * image

    expected = fields.conjugate_gradient(normal, rhs, max_iter=5)
    np.testing.assert_allclose(
        estimated, fields.sp.fft(expected, axes=(1, 2, 3)), rtol=1e-4, atol=2e-5
    )


def test_refocus_updates_both_phase_ratios():
    config = scanner_info("siemens-1mm")["field_mapping"].copy()
    config["refinement_iterations"] = 1
    frequencies = np.arange(-200, 201, 100)
    images = np.ones((5, 4, 4, 5, 6), np.complex64)
    # Initial B0 = -100 Hz selects the +100 Hz demodulation image, where
    # the phase differences encode +40 Hz and relative B1 = 1.4.
    images[2, 0] = np.exp(2j * np.pi * 0.001 * 100)
    images[3, 0] = np.exp(-2j * np.pi * 0.001 * 40)
    images[3, 1] = np.exp(-1j * 1.4**2 / 3.2)
    b0, b1 = fields._field_maps(images, frequencies, 5e-6, 556, config)
    np.testing.assert_allclose(b0, 40, atol=0.05)
    np.testing.assert_allclose(b1, 1.4, atol=0.001)


@pytest.mark.parametrize("size,voxel", [(220, 1.0), (300, 0.75)])
def test_cubic_interpolation_preserves_scanner_axes_and_crop(size, voxel):
    x, y, z = np.ogrid[:64, :64, :64]
    field = (x + y * 3 - z * 5).astype(np.float32)
    mapped = fields._imaging_grid(field, size, voxel, 4.0)
    coord = 32 + (np.arange(size) - size // 2) * voxel / 4
    expected = coord[:, None, None] + 3 * coord[None, :, None] - 5 * coord
    np.testing.assert_allclose(mapped, expected, atol=8e-5)


def test_half_mm_interpolation_uses_boundary_stencils():
    # Include voxels outside the interior cubic stencil at both ends.
    x, y, z = np.ogrid[:70, :70, :70]
    field = (x + 3 * y - 5 * z).astype(np.float32)
    result = fields._imaging_grid(field, 440, 0.5, 3.2)
    assert result.shape == (440,) * 3
    assert result.dtype == np.float32 and result.flags.c_contiguous
    coord = np.minimum(35 + (np.arange(440) - 220) * 0.5 / 3.2, 69)
    for i in (0, 1, 219, 438, 439):
        expected = coord[i] + 3 * coord[:, None] - 5 * coord
        np.testing.assert_allclose(result[i], expected.astype("f"), rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    "scanner,count,b1",
    [
        ("siemens-1mm", 5, 1.6),
        ("ge-1mm", 0, 1.0),
        ("siemens-075mm", 5, 1.05),
        ("siemens-05mm", 5, 1.4),
    ],
)
def test_field_defaults(monkeypatch, scanner, count, b1):
    calibration = PairedReadouts(
        np.ones((1, 2, 4), np.complex64),
        np.zeros((3, 2, 4), np.float32),
        np.ones((2, 4), np.float32),
    )

    def images(
        data, trajectory, dcf, dwell, iterations, field_map_coil_cg_iterations, xp, grid
    ):
        assert xp is np and field_map_coil_cg_iterations == 0
        assert iterations == count
        assert grid == (70 if scanner == "siemens-05mm" else 64)
        freq = np.arange(-200, 201, 100) if iterations else np.array([0])
        result = np.ones((len(freq), 4, 3, 3, 3), np.complex64)
        result[:, 1] = np.exp(
            1j * b1**2 / scanner_info(scanner)["field_mapping"]["b1_phase_factor"]
        )
        return freq, result

    def resample(x, size, voxel_mm, grid_voxel_mm):
        if scanner == "siemens-05mm":
            assert (size, voxel_mm, grid_voxel_mm) == (440, 0.5, 3.2)
        elif scanner == "siemens-075mm":
            assert (size, voxel_mm, grid_voxel_mm) == (300, 0.75, 4)
        return x

    monkeypatch.setattr(fields, "_contrast_images", images)
    monkeypatch.setattr(fields, "_imaging_grid", resample)
    preset = Protocol.load(
        "siemens-075mm-r4" if scanner == "siemens-075mm" else scanner
    )
    (b0, relative), record = fields.field_arrays(calibration, preset, "cpu")
    assert record["calibration_dwell_time_s"] == preset.dwell_time_s
    if scanner == "siemens-05mm":
        assert record["field_mapping"]["b1_phase_factor"] == 1.696512
    if scanner == "siemens-075mm":
        assert record["field_mapping"]["b1_phase_factor"] == 3.2
    np.testing.assert_allclose(b0, 0, atol=1e-4)
    np.testing.assert_allclose(relative, b1, atol=1e-5)
    assert record["field_mapping"]["refinement_iterations"] == count
    if scanner == "siemens-05mm":
        custom = preset.with_settings(
            archive=dict(calibration_dwell_time_s=2.5e-6, b1_phase_factor=1.7)
        )
        (_, alt), info = fields.field_arrays(calibration, custom, "cpu")
        assert info["calibration_dwell_time_s"] == 2.5e-6
        np.testing.assert_allclose(alt, b1 * np.sqrt(1.7 / 1.696512), atol=1e-5)
    calibration.dcf = np.empty((2, 0))
    with pytest.raises(ValueError, match="no eligible"):
        fields.field_arrays(calibration, preset, "cpu")


def test_missing_b1_uses_nearest_measured_phase():
    images = np.ones((4, 9, 5, 5), np.complex64)
    images[1, 0] = np.exp(0.64j)
    images[1, -1] = np.exp(1.44j)
    images[1, 1:-1] = 0
    cfg = scanner_info("ge-1mm")["field_mapping"]
    _, b1 = fields._phase_maps(images, cfg)
    np.testing.assert_allclose(b1[:4], 0.8, atol=1e-6)
    np.testing.assert_allclose(b1[-4:], 1.2, atol=1e-6)
    images[1] = 0
    with pytest.raises(ValueError, match="No valid"):
        fields._phase_maps(images, cfg)


@pytest.mark.parametrize(
    "size,voxel,grid,pitch", [(220, 1, 64, 4), (300, 0.75, 64, 4), (440, 0.5, 70, 3.2)]
)
def test_field_ramp_in_millimeters(size, voxel, grid, pitch):
    x = (np.arange(grid) - grid // 2) * pitch
    field = np.broadcast_to(x, (grid,) * 3)
    result = fields._imaging_grid(field, size, voxel, pitch)
    physical = (np.arange(size) - size // 2) * voxel
    expected = physical.clip(x.min(), x.max())
    np.testing.assert_allclose(result[0, 0], expected, rtol=0, atol=1e-4)

import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.spatial.transform import Rotation

from mrf_unroll import Protocol
from mrf_unroll._warnings import AcquisitionWarning
from mrf_unroll.archives import motion
from mrf_unroll.archives.motion import (
    correct_imaging,
    interpolate_imaging_poses,
    navigator_images,
    register_navigators,
)
from mrf_unroll.archives.tables import PairedReadouts
from mrf_unroll.errors import SetupError


@pytest.fixture(scope="module")
def phantom_navigators():
    # Independent forward model: move a textured object before Cartesian sampling.
    n, spacing = 64, 4.0
    center = np.full(3, n // 2)
    x, y, z = np.indices((n,) * 3) - center[:, None, None, None]
    support = ((x - 2) / 20) ** 2 + ((y + 3) / 17) ** 2 + ((z - 1) / 19) ** 2 < 1
    rng = np.random.default_rng(42)
    texture = gaussian_filter(rng.normal(size=support.shape), 1.5)
    ref = gaussian_filter(support.astype(float), 1) * (1 + 4 * texture)
    rotations = Rotation.from_euler(
        "xyz", [[0, 0, 0], [3, -2, 1.5], [-2, 2.5, -1]], degrees=True
    ).as_matrix()
    shifts = np.array([[0, 0, 0], [3, -4, 2], [-2, 3, 4]])
    moved = [
        affine_transform(
            ref, r.T, offset=center - r.T @ (center + t / spacing), order=3
        )
        for r, t in zip(rotations, shifts)
    ]
    nav = np.stack(
        [np.fft.fftn(np.fft.ifftshift(img)).reshape(-1, 32) for img in moved], axis=1
    )
    freq = np.fft.fftfreq(n)
    grid = np.array(np.meshgrid(freq, freq, freq, indexing="ij"), np.float32).reshape(
        3, -1, 1, 32
    )
    discard = 2
    k = np.pad(
        np.broadcast_to(grid, (3, *nav.shape)), ((0, 0), (discard, 0), (0, 0), (0, 0))
    )
    data = np.pad(
        np.stack([nav, 2j * nav]), ((0, 0), (discard, 0), (0, 0), (0, 0))
    ).astype("F")
    data[:, :discard] = 1e8
    weights = rng.uniform(0.5, 2, data.shape[1:]).astype("f")
    data /= weights
    images = navigator_images(data, PairedReadouts(data, k, weights), discard, np)
    return images, np.abs(np.stack(moved, axis=-1)), rotations, shifts, spacing


def test_navigator_adjoint_and_coil_combination(phantom_navigators):
    images, magnitude, _, _, _ = phantom_navigators
    # FFT and adjoint NUFFT normalizations differ by a common scale.
    np.testing.assert_allclose(
        images / images.max(),
        magnitude / magnitude.max(),
        atol=0.012,
    )


@pytest.mark.parametrize(
    ("backend", "max_rms_mm"), [("afni", 0.05), ("simpleitk", 0.2)]
)
def test_navigator_estimation_and_imaging_correction(
    phantom_navigators, backend, max_rms_mm
):
    if backend == "afni" and not shutil.which("3dvolreg"):
        pytest.skip("AFNI 3dvolreg is unavailable")
    pytest.importorskip("nibabel" if backend == "afni" else "SimpleITK")
    images, _, rotations, shifts, spacing = phantom_navigators
    poses = register_navigators(images, spacing, backend)
    np.testing.assert_allclose(poses[:, :3, 3], shifts, atol=0.45)
    error = Rotation.from_matrix(poses[:, :3, :3] @ rotations.transpose(0, 2, 1))
    assert np.max(error.magnitude()) < np.deg2rad(0.5)
    # RMS displacement of points on an 80 mm sphere catches subvoxel errors
    # from applying the right rotation about the wrong physical origin.
    translation_sq = np.sum((poses[:, :3, 3] - shifts) ** 2, axis=1)
    rotation_sq = np.sum((poses[:, :3, :3] - rotations) ** 2, axis=(1, 2))
    assert np.sqrt(translation_sq + 80**2 / 3 * rotation_sq).max() < max_rms_mm

    # Each point's moved position predicts the acquired complex signal directly.
    # Compare corrected samples with the stationary point on the returned trajectory.
    check_point_signal(poses, rotations, shifts, atol=0.08, bandwidth=0.03)


def check_point_signal(poses, rotations, shifts, atol, bandwidth):
    rng = np.random.default_rng(91)
    point = np.array([12, -8, 16])
    voxel_mm = 1.5
    k = rng.uniform(-bandwidth, bandwidth, (3, 83, len(shifts), 7)).astype("f")

    def sample(coords, positions):
        phase = np.einsum("isgt,gi->sgt", coords, positions) / voxel_mm
        return np.array([1, 2j])[:, None, None, None] * np.exp(-2j * np.pi * phase)

    moving = sample(k, rotations @ point + shifts).astype("F")
    rotated = correct_imaging(moving, k, poses, voxel_mm)
    ideal = np.einsum("gij,isgt->jsgt", rotations, k)
    np.testing.assert_allclose(rotated, ideal, atol=atol * bandwidth)
    np.testing.assert_allclose(
        moving, sample(rotated, np.broadcast_to(point, shifts.shape)), atol=atol
    )


def test_group_correction_with_exact_poses():
    r = Rotation.from_euler("xyz", [[0, 0, 0], [18, -23, 6]], degrees=True).as_matrix()
    t = np.array([[0, 0, 0], [4, 7, -9]])
    matrices = np.tile(np.eye(4), (2, 1, 1))
    matrices[:, :3, :3], matrices[:, :3, 3] = r, t
    check_point_signal(matrices, r, t, atol=2e-5, bandwidth=0.5)


def test_missing_navigators():
    with pytest.raises(ValueError, match="navigator TRs"):
        navigator_images(np.empty((1, 32, 2, 0)), None, 10, np)


def test_archive_missing_afni_uses_simpleitk(phantom_navigators, monkeypatch):
    pytest.importorskip("SimpleITK")
    images, _, _, _, mm = phantom_navigators
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(motion, "navigator_images", lambda *a, **kw: images)
    monkeypatch.setattr(motion, "correct_imaging", lambda *a: None)
    paired = SimpleNamespace(
        navigator=SimpleNamespace(kspace=np.empty((1, 1, 3, 16))),
        imaging=SimpleNamespace(kspace=np.empty((1, 1, 3, 1)), trajectory=None),
        metadata={},
    )
    protocol = Protocol.load("siemens-1mm")
    with pytest.warns(AcquisitionWarning, match="3dvolreg.*SimpleITK") as caught:
        record, _ = motion.correct_archive_motion(paired, protocol, np, "cpu", {})
    assert len(caught) == 1
    assert record["method"] == "simpleitk"
    assert record["requested_method"] == protocol.archive.motion == "afni"
    assert record["reason"] == "afni_unavailable"
    np.testing.assert_allclose(
        record["reference_to_group_xyz_mm"],
        register_navigators(images, mm, "simpleitk"),
        atol=1e-6,
    )


def test_afni_registration_errors_propagate(monkeypatch):
    def fail(*args):
        raise RuntimeError("3dvolreg failed")

    monkeypatch.setattr(shutil, "which", lambda cmd: "/bin/3dvolreg")
    monkeypatch.setattr(motion, "_register_afni", fail)
    images = np.indices((8, 8, 8, 2))[0].astype(np.float32)
    with pytest.raises(RuntimeError, match="3dvolreg failed"):
        register_navigators(images, 4, "afni")


def test_missing_both_registration_backends(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setitem(sys.modules, "SimpleITK", None)
    images = np.indices((8, 8, 8, 2))[0].astype(np.float32)
    with pytest.warns(AcquisitionWarning, match="3dvolreg.*SimpleITK"):
        with pytest.raises(SetupError, match="navigator.*--motion none"):
            register_navigators(images, 4)


def test_registration_single_group_and_unusable_images():
    pytest.importorskip("nibabel")
    image = np.indices((8, 8, 8))[0].astype(np.float32)[..., None]
    np.testing.assert_array_equal(register_navigators(image, 4), np.eye(4)[None])
    with pytest.raises(ValueError, match="spatial contrast"):
        register_navigators(np.zeros_like(image), 4)
    with pytest.raises(ValueError, match="finite"):
        register_navigators(image * np.nan, 4)


def test_submillimeter_motion_rounds_after_rotation_and_phase():
    rng = np.random.default_rng(42)
    k = rng.uniform(-0.49, 0.49, (3, 257, 1, 5)).astype("f")
    data = np.ones((1, *k.shape[1:]), "F")
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec([0.004, -0.021, 0.003]).as_matrix()
    pose[:3, 3] = [3.45678, -7.65432, 1.3054]
    rotated = correct_imaging(data, k, pose[None], 0.5)
    expected = pose[:3, :3].T @ k.reshape(3, -1).astype(float)
    phase = np.exp(4j * np.pi * (pose[:3, 3] @ k.reshape(3, -1)))
    assert rotated.dtype == np.float32
    np.testing.assert_array_equal(rotated.reshape(3, -1), expected.astype("f"))
    np.testing.assert_allclose(data.ravel(), phase, rtol=0, atol=5e-8)


def test_navigator_frequency_shift_and_grid(monkeypatch):
    import sigpy as sp

    shape = (32, 1, 16)
    data = np.ones((1, *shape), "F")
    k = np.full((3, *shape), 0.25, "f")
    stream = PairedReadouts(data, k, np.ones(shape, "f"))

    def check(samples, coords, oshape):
        assert samples.dtype == np.complex128
        assert oshape == (1, 100, 100, 100)
        np.testing.assert_array_equal(coords, 25)
        expected = np.exp(2j * np.pi * 1000 * 2e-6 * np.arange(10, 32))
        np.testing.assert_allclose(samples[0, :, 0], expected, atol=1e-7)
        return np.ones(oshape, "F")

    monkeypatch.setattr(sp, "nufft_adjoint", check)
    images = navigator_images(data, stream, 10, np, edge=100, cycles_per_sample=0.002)
    assert images.shape == (100, 100, 100, 1)
    assert images.dtype == np.float32
    np.testing.assert_array_equal(data, 1)


def test_only_cg_calibrates_navigator_maps(monkeypatch):
    from mrf_unroll.archives import navigator_sense

    rng = np.random.default_rng(12)
    shape = (32, 2, 16)  # samples, groups, TRs
    k = rng.uniform(-0.18, 0.18, (3, *shape)).astype("f")
    y = np.broadcast_to(np.array([1, 1j], "F")[:, None, None, None], (2, *shape))
    stream = PairedReadouts(y, k, np.ones(shape, np.float32))
    calibrations, solves = [], []
    solve = navigator_sense.conjugate_gradient

    def track_calibration(acs, xp, *, shape, calib_width, **settings):
        calibrations.append(1)
        assert acs.shape == (2, calib_width, calib_width, calib_width)
        assert shape == (64, 64, 64)
        direction = np.array([1, 1j], dtype=np.complex64) / np.sqrt(np.float32(2))
        return np.broadcast_to(direction[:, None, None, None], (2, *shape))

    def track_solver(*args, max_iter):
        solves.append(max_iter)
        return solve(*args, max_iter=max_iter)

    monkeypatch.setattr(navigator_sense, "estimate_espirit", track_calibration)
    monkeypatch.setattr(navigator_sense, "conjugate_gradient", track_solver)
    rss = navigator_images(y, stream, 2, np, method="rss")
    assert not calibrations and not solves
    cg = navigator_images(y, stream, 2, np, method="cg", cg_steps=3)
    assert calibrations == [1] and solves == [3, 3]
    assert cg.shape == rss.shape and cg.dtype == rss.dtype
    assert np.isfinite(cg).all()
    # Both coils measured a point at the FFT origin.
    for group in range(shape[1]):
        assert np.unravel_index(cg[..., group].argmax(), cg.shape[:3]) == (32, 32, 32)


@pytest.mark.parametrize("measured", [True, False])
def test_interpolated_correction_of_moving_point(measured):
    # Explicit readout-center times. Include dead time between groups and
    # unequal TR durations to distinguish elapsed time from ordinal TR index.
    ng, ni, nv = 3, 4, 2
    if measured:
        times = np.array(
            [[0, 1, 3, 6, 7, 9], [14, 16, 18, 20, 24, 28], [35, 36, 39, 42, 43, 45]]
        )
        anchors = np.array([8, 26, 44])
    else:
        times = np.arange(ng * (ni + nv)).reshape(ng, -1)
        anchors = np.array([4.5, 10.5, 16.5])

    # Known constant angular and translational velocities, including a
    # rotation across 180 degrees and a non-identity starting orientation.
    axis = np.array([1.0, -2.0, 3.0]) / np.sqrt(14)
    start = Rotation.from_euler("yx", [23, -17], degrees=True)

    def pose(t):
        frac = np.maximum(t - anchors[0], 0) / (anchors[-1] - anchors[0])
        angle = np.deg2rad(165 + 50 * frac)
        rotation = (
            start * Rotation.from_rotvec(angle.ravel()[:, None] * axis)
        ).as_matrix()
        translation = [2, -3, 4] + frac[..., None] * np.array([6, 4, -9])
        return rotation.reshape((*t.shape, 3, 3)), translation

    measured_poses = np.tile(np.eye(4), (ng, 1, 1))
    measured_poses[:, :3, :3], measured_poses[:, :3, 3] = pose(anchors)
    interpolated = interpolate_imaging_poses(
        measured_poses, ni, nv, times if measured else None
    )
    rotations, shifts = pose(times[:, :ni])
    np.testing.assert_allclose(interpolated[..., :3, :3], rotations, atol=1e-14)
    np.testing.assert_allclose(interpolated[..., :3, 3], shifts, atol=1e-14)

    rng = np.random.default_rng(92)
    k = rng.uniform(-0.35, 0.35, (3, 31, ng, ni)).astype("f")
    point = np.array([12, -8, 16])
    spacing = 1.5
    positions = rotations @ point + shifts
    phase = np.einsum("isgt,gti->sgt", k, positions)
    acquired = np.exp(-2j * np.pi / spacing * phase)[None].astype("F")
    corrected = acquired.copy()
    coords = correct_imaging(corrected, k, interpolated, spacing)
    expected_k = np.einsum("gtij,isgt->jsgt", rotations, k)
    np.testing.assert_allclose(coords, expected_k, atol=1e-7)
    ideal = np.exp(-2j * np.pi / spacing * np.einsum("isgt,i->sgt", expected_k, point))
    np.testing.assert_allclose(corrected[0], ideal, atol=4e-6)
    held = acquired.copy()
    held_k = correct_imaging(held, k, measured_poses, spacing)
    held_ideal = np.exp(-2j * np.pi / spacing * np.einsum("isgt,i->sgt", held_k, point))
    assert np.mean(np.abs(held[0, :, 1:] - held_ideal[:, 1:])) > 0.1


def test_interpolation_single_group_and_bad_timestamps():
    pose = np.eye(4)[None]
    pose[0, :3, 3] = [1, 2, 3]
    expected = np.repeat(pose[:, None], 4, axis=1)
    np.testing.assert_array_equal(interpolate_imaging_poses(pose, 4, 2), expected)
    with pytest.raises(ValueError, match="readout times"):
        interpolate_imaging_poses(pose, 4, 2, [[0, 1, 2, 2, 4, 5]])


def test_cg_navigator_maps_are_independent_of_signal_units():
    pytest.importorskip("mrinufft.extras.smaps")
    from mrf_unroll.archives.navigator_sense import navigator_sensitivities

    rng = np.random.default_rng(12)
    shape = (32, 2, 16)
    k = rng.uniform(-0.18, 0.18, (3, *shape)).astype("f")
    # Repeated trajectory and opposite group phases would cancel in a plain sum.
    k[:, :, 1] = k[:, :, 0]
    direction = np.array([1, 0.5j], "F")
    y = np.broadcast_to(direction[:, None, None, None], (2, *shape)).copy()
    y[:, :, 1] *= -1
    stream = PairedReadouts(y, k, np.ones(shape, np.float32))
    reference = navigator_sensitivities(y, stream, 2, np)
    center = reference[:, 32, 32, 32]
    np.testing.assert_allclose(np.linalg.norm(center), 1, atol=1e-5)
    np.testing.assert_allclose(center / center[0], direction, atol=1e-5)
    for scale in (1e-10, 1e12):
        maps = navigator_sensitivities(y * scale, stream, 2, np)
        assert np.isfinite(maps).all()
        np.testing.assert_allclose(
            maps[:, 32, 32, 32], reference[:, 32, 32, 32], atol=1e-5
        )


def test_invalid_motion_rejected_before_in_place_phasing():
    data = np.ones((1, 3, 2, 3), np.complex64)
    coords = np.ones((3, *data.shape[1:]), np.float32)
    poses = np.tile(np.eye(4), (2, 3, 1, 1))
    poses[0, :, 0, 3] = 0.25
    for spacing in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="voxel spacing"):
            correct_imaging(data, coords, poses, spacing)
        np.testing.assert_array_equal(data, 1)
    poses[-1, -1, 0, 3] = np.nan
    with pytest.raises(ValueError, match="finite poses"):
        correct_imaging(data, coords, poses, 1.0)
    np.testing.assert_array_equal(data, 1)

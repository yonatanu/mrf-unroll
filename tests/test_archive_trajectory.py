import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from mrf_unroll.archives import tables as trajectory


@pytest.mark.parametrize("optional", [True, False])
def test_pair_archive(tmp_path, monkeypatch, optional):
    assets = tmp_path / "assets" / "siemens-1mm"
    assets.mkdir(parents=True)
    tables = {}
    raw = {}
    k = {}
    dcf = {}
    # Two acquired groups, R3, across two full cycles of the arm schedule.
    nav_trs = 2 if optional else 0
    cal_trs = 8 if optional else 0
    for role, table_shape, data_shape in [
        ("imaging", (5, 6, 6), (2, 6, 2, 5)),
        ("navigator", (4, 1, 8), (2, nav_trs, 2, 4)),
        ("calibration", (5, 8), (cal_trs, 2, 2)),
    ]:
        dcf[role] = np.arange(np.prod(table_shape), dtype=np.float32).reshape(
            table_shape
        )
        k[role] = np.stack([dcf[role] + offset for offset in (0, 500, 900)], axis=1)
        if role == "calibration":
            k[role][:, :, 0] = 0
            k[role][:, 0, 0] = np.arange(5)
        tables[role] = dict(readout_samples=data_shape[-1])
        for field, values in (
            ("trajectory", k[role].swapaxes(0, 1)),
            ("dcf", dcf[role]),
        ):
            path = assets / f"{role}_{field}.npy"
            np.save(path, values)
            tables[role][field] = dict(
                file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
            if not optional and role != "imaging":
                path.unlink()
        raw[role] = (
            np.arange(np.prod(data_shape), dtype=np.float32)
            .reshape(data_shape)
            .astype(np.complex64)
        )
    meta = dict(
        scanner="siemens-1mm",
        coils=2,
        imaging_trs=6,
        imaging_groups=2,
        arm_stride=3,
        acceleration=24,
        navigator_trs=nav_trs,
        retained_calibration_trs=cal_trs,
    )
    monkeypatch.setattr(trajectory, "scanner_info", lambda name: {"tables": tables})
    scan = SimpleNamespace(
        metadata=meta,
        imaging=raw["imaging"].transpose(2, 3, 0, 1),
        navigator=raw["navigator"].transpose(2, 3, 0, 1),
        calibration=raw["calibration"].transpose(1, 2, 0),
    )
    data = trajectory.pair_readouts(scan, assets.parent)
    assert data.metadata["arm_stride"] == 3
    assert data.metadata["acceleration"] == 24
    for role, arr in raw.items():
        stream = getattr(data, role)
        axes = (1, 2, 0) if role == "calibration" else (2, 3, 0, 1)
        np.testing.assert_array_equal(stream.kspace, arr.transpose(axes))
        assert stream.trajectory.shape == (3, *stream.kspace.shape[1:])
        assert stream.dcf.shape == stream.kspace.shape[1:]
    for group in range(2):
        for t, first in enumerate([0, 2, 1, 0, 2, 1]):
            arm = 3 * group + first
            np.testing.assert_array_equal(
                data.imaging.trajectory[:, :, group, t], k["imaging"][:, :, arm, t].T
            )
            np.testing.assert_array_equal(
                data.imaging.dcf[:, group, t], dcf["imaging"][:, arm, t]
            )
        for t in range(nav_trs):
            np.testing.assert_array_equal(
                data.navigator.trajectory[:, :, group, t],
                k["navigator"][:, :, 0, 6 + t].T,
            )
            np.testing.assert_array_equal(
                data.navigator.dcf[:, group, t], dcf["navigator"][:, 0, 6 + t]
            )
    for t in range(cal_trs):
        np.testing.assert_array_equal(
            data.calibration.trajectory[:, :, t], 2 * k["calibration"][:2, :, t // 4].T
        )
        np.testing.assert_array_equal(
            data.calibration.dcf[:, t], dcf["calibration"][:2, t // 4]
        )
    if optional:
        assert data.navigator.trajectory.strides[2] == 0
        (assets / "navigator_dcf.npy").write_bytes(b"changed asset")
        with pytest.raises(ValueError, match="Checksum mismatch"):
            trajectory.pair_readouts(scan, assets.parent)


@pytest.mark.parametrize("role", ["imaging", "navigator"])
def test_seven_t_table_crop_before_pairing(role, monkeypatch, tmp_path):
    from types import SimpleNamespace

    scanner = "siemens-05mm"
    entry = trajectory.scanner_info(scanner)["tables"][role]
    samples = entry["readout_samples"]
    length = entry["table_samples"]
    # Emulate extra samples at the tail and a distinct navigator TR offset.
    w = np.arange(length * 4, dtype=np.float32).reshape(length, 1, 4)
    k = np.stack([w, -w, 2 * w], axis=1)
    monkeypatch.setattr(trajectory, "verify", lambda *args: None)

    def save():
        np.save(tmp_path / entry["trajectory"]["file"], k.swapaxes(0, 1))
        np.save(tmp_path / entry["dcf"]["file"], w)

    save()
    offset = 2 if role == "navigator" else 0
    meta = dict(scanner=scanner, arm_stride=1, imaging_trs=2)
    stream = SimpleNamespace(shape=(1, samples, 1, 4 - offset))
    scan = SimpleNamespace(metadata=meta, **{role: stream})
    coords, weights = trajectory._stream_tables(scan, role, tmp_path)
    np.testing.assert_array_equal(weights, w[:3456, :, offset:])
    np.testing.assert_array_equal(coords, k[:3456, :, :, offset:].swapaxes(0, 1))
    k, w = k[:-1], w[:-1]
    save()
    with pytest.raises(ValueError, match="table length"):
        trajectory._stream_tables(scan, role, tmp_path)


def test_calibration_radius_and_groups():
    coords = np.zeros((3, 5, 8), dtype=np.float32)
    coords[0, :, 0] = [0, 1, 2, 3, 4]
    weights = np.ones((5, 8), dtype=np.float32)
    k, dcf = trajectory._calibration(coords, weights, (3, 8), "ge-1mm")
    np.testing.assert_array_equal(k[:, :, 3], 2 * coords[:, :3, 0])
    np.testing.assert_array_equal(dcf[:, 3], weights[:3, 0])
    with pytest.raises(ValueError, match="prefix"):
        trajectory._calibration(coords, weights, (3, 8), "siemens-1mm")
    with pytest.raises(ValueError, match="four-contrast"):
        trajectory._calibration(coords, weights, (2, 7), "siemens-1mm")


def test_imaging_group_bounds():
    k = np.zeros((3, 5, 2, 6))
    d = np.ones((5, 2, 6))
    coords, weights = trajectory._imaging(k, d, (5, 2, 6), 1)
    np.testing.assert_array_equal(coords, k)
    np.testing.assert_array_equal(weights, d)
    with pytest.raises(ValueError, match="exceed"):
        trajectory._imaging(k, d, (5, 2, 6), 2)

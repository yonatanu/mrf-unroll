import numpy as np
import pytest

from mrf_unroll.models import model_info
from mrf_unroll.protocol import Protocol, RetrospectiveSampling
from mrf_unroll.sampling import interleaved_indices
from mrf_unroll.scanners import R1_GROUPS_1MM, scanner_info


def test_r1_groups_per_resolution():
    assert R1_GROUPS_1MM == model_info("3t-1mm")["r1_groups_per_tr"] == 48
    for model in ("3t-075mm-r4", "3t-075mm-r6"):
        assert (
            scanner_info("siemens-075mm")["r1_groups"]
            == model_info(model)["r1_groups_per_tr"]
            == 72
        )


@pytest.mark.parametrize("setting", ["true", "{}", "null", "false", None])
def test_protocol_sampling_yaml(setting, tmp_path):
    path = tmp_path / "protocol.yaml"
    text = "scanner: ge-1mm\nmodel: ge-1mm\narchive: {}\n"
    if setting is not None:
        text = text.replace(
            "archive: {}", f"archive:\n  retrospective_sampling: {setting}"
        )
    path.write_text(text)
    expected = RetrospectiveSampling(32, 16) if setting in ("true", "{}") else None
    assert Protocol.load(path).sampling_for(48) == expected


@pytest.mark.parametrize("key", ["source_groups", "retained_groups"])
def test_custom_schedule_requires_both_counts(key):
    with pytest.raises(ValueError, match="source_groups and retained_groups"):
        Protocol.load("siemens-075mm-r4").with_settings(
            archive={"retrospective_sampling": {key: 16}}
        )


def test_switching_checkpoints_preserves_only_explicit_schedules(tmp_path):
    scanner = "siemens-075mm-r4"
    preset = Protocol.load(scanner)
    default = preset.with_settings(archive=dict(retrospective_sampling=True))
    path = tmp_path / "protocol.yaml"
    default.save(path)
    for p in (default, Protocol.load(path)):
        r6 = p.with_settings(model="3t-075mm-r6")
        assert r6.sampling_for(72).retained_groups == 12
    explicit = preset.with_settings(
        archive={"retrospective_sampling": {"source_groups": 72, "retained_groups": 18}}
    )
    r6 = explicit.with_settings(model="3t-075mm-r6")
    assert r6.sampling_for(72).retained_groups == 18


def test_sampling_flag_respects_configured_schedule():
    scanner = "ge-1mm"
    custom = Protocol.load(scanner).with_settings(
        archive={"retrospective_sampling": {"source_groups": 48, "retained_groups": 24}}
    )
    from mrf_unroll.cli import _archive_settings, _parser

    args = vars(
        _parser().parse_args(
            [
                "archive-recon",
                "scan",
                "--out",
                "out",
                "--protocol",
                scanner,
                "--retrospective-sampling",
            ]
        )
    )
    assert _archive_settings(custom, args) == custom
    disabled = custom.with_settings(archive=dict(retrospective_sampling=False))
    assert disabled.archive.retrospective_sampling is None


@pytest.mark.parametrize("scanner", ["siemens-1mm", "ge-1mm"])
@pytest.mark.parametrize("source", [16, 48])
def test_reject_1mm_r3_outside_first_32_arms(scanner, source):
    custom = Protocol.load(scanner).with_settings(
        archive={
            "retrospective_sampling": {"source_groups": source, "retained_groups": 16}
        }
    )
    with pytest.raises(ValueError, match="first 32"):
        custom.sampling_for(48)


@pytest.mark.parametrize(
    "source,keep", [(0, 16), (33, 16), (32, 0), (32, True), (16, 32)]
)
def test_invalid_pattern(source, keep):
    with pytest.raises(ValueError):
        RetrospectiveSampling(source, keep)


def test_7t_custom_sampling_keeps_checkpoint(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text(
        "scanner: siemens-05mm\nmodel: 7t-05mm-r4\narchive:\n"
        "  retrospective_sampling: {source_groups: 72, retained_groups: 24}\n"
    )
    protocol = Protocol.load(path)
    assert protocol.model == "7t-05mm-r4-ch48"
    assert protocol.sampling_for(72) == RetrospectiveSampling(72, 24)


def test_075mm_rejects_wrong_grid_or_checkpoint():
    from mrf_unroll.archives.pipeline import validate_archive

    p = Protocol.load("siemens-075mm-r4")
    with pytest.raises(ValueError, match="grid"):
        validate_archive(p.with_settings(sensitivity={"matrix": [320] * 3}))
    with pytest.raises(ValueError, match="checkpoint"):
        p.with_settings(model="7t-05mm-r4")


SCHEDULES = [
    ("siemens-1mm", 48, 32, 16, [0, 1]),
    ("ge-1mm", 48, 32, 16, [0, 1]),
    ("siemens-075mm-r4", 72, 72, 18, [0, 3, 2, 1]),
    ("siemens-075mm-r6", 72, 48, 12, [0, 3, 2, 1]),
    ("siemens-05mm", 72, 72, 18, [0, 3, 2, 1]),
]


@pytest.mark.parametrize("name,full,used,keep,cycle", SCHEDULES)
def test_readout_schedule(name, full, used, keep, cycle):
    preset = Protocol.load(name)
    assert preset.sampling_for(full) is None
    p = preset.with_settings(archive=dict(retrospective_sampling=True))
    assert p.sampling_for(full) == RetrospectiveSampling(used, keep)
    with pytest.raises(ValueError, match="R1"):
        p.sampling_for(keep)
    arm, tr = interleaved_indices(keep, 500, used // keep)
    np.testing.assert_array_equal(
        arm, np.arange(keep)[:, None] * len(cycle) + np.resize(cycle, 500)
    )
    np.testing.assert_array_equal(tr, np.arange(500))


@pytest.mark.parametrize("name,full,used,keep,cycle", SCHEDULES)
@pytest.mark.parametrize("mode", ["linear", "group"])
def test_motion_before_and_after_selection(
    name, full, used, keep, cycle, mode, monkeypatch
):
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from mrf_unroll.archives import layout, motion
    from mrf_unroll.archives.tables import _imaging

    p = Protocol.load(name).with_settings(
        archive=dict(retrospective_sampling=True, motion_interpolation=mode)
    )
    scanner = p.scanner
    config = scanner_info(scanner)
    for entry in config["tables"].values():
        monkeypatch.setitem(entry, "readout_samples", 3)
    nt, nv = 500, 16
    prefix = config["adc_prefix"]
    rng = np.random.default_rng(456)
    ticks = rng.uniform(1, 2, (full, nt + nv)).cumsum().reshape(full, -1)
    header = dict(
        sequence=config["sequences"][0],
        imaging_groups=full,
        dummy_groups=0,
        group_trs=nt + nv,
        calibration_trs=0,
        bs_enabled=False,
        adc_samples=3 + prefix,
        coils=1,
        arm_stride=1,
        readout_time_ticks=ticks.tolist(),
    )
    raw = rng.standard_normal((full, nt + nv, 1, 3 + prefix)).astype("F")
    data, nav, _, meta = layout.write_groups(
        scanner, header, raw, sampling_for=p.sampling_for
    )
    assert meta["imaging_groups"] == keep and meta["acceleration"] == full / keep
    assert meta["arm_stride"] == len(cycle) and meta["acquired_groups"] == full
    np.testing.assert_array_equal(
        nav, raw[:used, nt:, :, prefix:].transpose(2, 3, 0, 1)
    )
    trajectory = rng.uniform(-0.5, 0.5, (3, 3, full, nt)).astype("f")
    coords, _ = _imaging(
        trajectory, np.ones(trajectory.shape[1:]), data.shape[1:], len(cycle)
    )
    poses = np.repeat(np.eye(4)[None], full, axis=0)
    poses[:, :3, 3] = rng.normal(size=(full, 3))
    poses[:, :3, :3] = Rotation.from_rotvec(
        rng.normal(size=(full, 3)) * 0.1
    ).as_matrix()
    monkeypatch.setattr(motion, "navigator_images", lambda *a, **kw: None)
    monkeypatch.setattr(
        motion, "_register_navigators", lambda *a: (poses[:used], p.archive.motion)
    )
    paired = SimpleNamespace(
        metadata=meta,
        imaging=SimpleNamespace(kspace=data, trajectory=coords),
        navigator=SimpleNamespace(kspace=nav),
    )
    _, actual = motion.correct_archive_motion(paired, p, np, "cpu", {})
    reference = raw[:, :nt, :, prefix:].transpose(2, 3, 0, 1).copy()
    if mode == "linear":
        poses = motion.interpolate_imaging_poses(poses, nt, nv, ticks)
    rotated = motion.correct_imaging(
        reference, trajectory, poses, config["imaging_voxel_mm"]
    )
    arm, tr = interleaved_indices(keep, nt, len(cycle))
    np.testing.assert_allclose(data, reference[:, :, arm, tr], atol=1e-6)
    np.testing.assert_allclose(actual, rotated[:, :, arm, tr], atol=1e-6)

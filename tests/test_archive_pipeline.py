import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from mrf_unroll._core import misc
from mrf_unroll.archives import motion as archive_motion
from mrf_unroll.archives import pipeline
from mrf_unroll.archives.reader import ArchiveReadouts
from mrf_unroll.archives.tables import PairedArchive, PairedReadouts
from mrf_unroll.cli import main
from mrf_unroll.protocol import Protocol
from mrf_unroll.scanners import scanner_info


def test_cache_cleanup(monkeypatch):
    import cupy

    calls = []
    cuda = misc.torch.cuda
    monkeypatch.setattr(misc, "gc", SimpleNamespace(collect=lambda: calls.append("gc")))
    monkeypatch.setattr(cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda, "empty_cache", lambda: calls.append("torch"))
    monkeypatch.setattr(cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(
        cupy.fft.config,
        "get_plan_cache",
        lambda: SimpleNamespace(clear=lambda: calls.append("fft")),
    )
    monkeypatch.setattr(
        cupy,
        "get_default_memory_pool",
        lambda: SimpleNamespace(free_all_blocks=lambda: calls.append("pool")),
    )

    misc.clean_cache()
    assert calls == ["gc", "torch"]
    calls.clear()
    misc.clean_cache(clear_cupy=True)
    assert calls == ["gc", "torch", "sync", "fft", "pool"]
    calls.clear()
    monkeypatch.setattr(cuda, "is_available", lambda: False)
    misc.clean_cache(clear_cupy=True)
    assert calls == ["gc"]


@pytest.mark.parametrize(
    "scanner,save,has_cal,motion,navigator_trs,interpolation",
    [
        ("siemens-1mm", False, True, "none", 0, None),
        ("ge-1mm", True, True, "none", 15, None),
        ("siemens-1mm", True, False, None, 0, None),
        ("ge-1mm", True, False, None, 16, None),
        ("ge-1mm", True, True, "simpleitk", 15, None),
        ("siemens-1mm", True, True, "simpleitk", 16, "group"),
        ("siemens-1mm", True, True, None, 16, None),
        ("siemens-075mm", True, True, None, 0, None),
        ("siemens-075mm", True, True, None, 40, None),
        ("siemens-075mm", True, True, "none", 40, None),
        ("siemens-05mm", True, True, None, 80, None),
        ("siemens-05mm", True, True, "none", 80, None),
        ("siemens-05mm", True, True, None, 15, None),
    ],
)
def test_archive_handoff(
    tmp_path,
    monkeypatch,
    recwarn,
    scanner,
    save,
    has_cal,
    motion,
    navigator_trs,
    interpolation,
):
    import cupy

    monkeypatch.setattr(pipeline, "cuda_device", pipeline.torch.device)
    navigator_method = "cg" if motion == "simpleitk" else "rss"
    steps = 3 if navigator_method == "cg" else 2
    seven_t = scanner == "siemens-05mm"
    backend = motion or "afni"
    applied = backend != "none" and navigator_trs >= 16
    tables = scanner_info(scanner)["tables"]
    roles = ("imaging", "navigator", "calibration")
    tails = [
        (tables["imaging"]["readout_samples"], 1, 500),
        (tables["navigator"]["readout_samples"], 1, navigator_trs),
        (tables["calibration"]["readout_samples"], 4 if has_cal else 0),
    ]
    arrays = {r: np.ones((1, *tail), np.complex64) for r, tail in zip(roles, tails)}
    meta = dict(
        allow_unknown_sequence=False,
        scanner=scanner,
        arm_stride=3,
        acceleration=scanner_info(scanner)["r1_groups"],
        coils=1,
        imaging_trs=500,
        navigator_trs=tails[1][-1],
        imaging_groups=1,
        retained_calibration_trs=tails[-1][-1],
    )
    if scanner.startswith("siemens-"):
        meta["readout_time_ticks"] = [np.arange(500 + navigator_trs).tolist()]
    raw = ArchiveReadouts(**arrays, metadata=meta)
    streams = {
        r: PairedReadouts(
            y, np.zeros((3, *y.shape[1:]), np.float32), np.ones(y.shape[1:], np.float32)
        )
        for r, y in arrays.items()
    }
    k = streams["imaging"].trajectory
    streams["imaging"].trajectory = np.empty_like(k.swapaxes(0, 1), order="C").swapaxes(
        0, 1
    )
    streams["imaging"].trajectory[...] = k
    paired = PairedArchive(**streams, metadata=meta)
    monkeypatch.setattr(pipeline, "read_archive", lambda *a, **kw: raw)
    monkeypatch.setattr(pipeline, "model_path", lambda *a: tmp_path)
    monkeypatch.setattr(pipeline, "asset_directory", lambda *a: tmp_path)
    monkeypatch.setattr(pipeline, "pair_readouts", lambda *a: paired)
    monkeypatch.setattr(pipeline.torch.cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(pipeline.torch.cuda, "current_device", lambda: 0)
    synchronized_devices = []
    monkeypatch.setattr(pipeline.torch.cuda, "synchronize", synchronized_devices.append)
    monkeypatch.setattr(cupy.cuda, "Device", lambda d: nullcontext())
    cleanup = []
    monkeypatch.setattr(
        pipeline, "clean_cache", lambda *, clear_cupy=False: cleanup.append(clear_cupy)
    )
    compressed = {r: v.copy() for r, v in arrays.items()}
    monkeypatch.setattr(
        pipeline,
        "compress_and_center_arrays",
        lambda *a, **kw: (
            compressed,
            np.eye(1),
            {"shift_mm": [1, 2, 3], "retained_coil_energy": 0.9},
        ),
    )
    sens = np.ones((2, 2, 2, 1), np.complex64)
    b0 = np.zeros((2, 2, 2), np.float32)
    b1 = np.ones_like(b0)

    def imaging_sensitivities(imaging, protocol, device):
        assert cleanup == [False]
        data = imaging.kspace
        assert data is compressed["imaging"] and imaging is paired.imaging
        np.testing.assert_array_equal(data, (1j if applied else 1) * arrays["imaging"])
        np.testing.assert_array_equal(imaging.trajectory, 0.125 if applied else 0)
        return sens, 10

    monkeypatch.setattr(pipeline, "sensitivity_arrays", imaging_sensitivities)

    if applied:

        def mock_images(
            data, stream, discard, xp, *, method, cg_steps, edge, cycles_per_sample
        ):
            assert edge == (100 if seven_t else 64)
            assert cycles_per_sample == (0.002 if seven_t else 0)
            assert (method, cg_steps) == (navigator_method, steps)
            assert data is compressed["navigator"]
            assert stream is paired.navigator and discard == 10
            return np.ones((edge, edge, edge, 1), np.float32)

        def mock_correction(data, trajectory, matrices, voxel_mm, xp):
            assert matrices.shape == (
                (1, 4, 4) if interpolation == "group" else (1, 500, 4, 4)
            )
            assert voxel_mm == scanner_info(scanner)["imaging_voxel_mm"]
            assert data is compressed["imaging"]
            data *= 1j
            return trajectory + 0.125

        def mock_registration(images, voxel_mm, selected_backend):
            assert voxel_mm == (2.5 if seven_t else 4) and selected_backend == backend
            return np.eye(4)[None], selected_backend

        monkeypatch.setattr(archive_motion, "navigator_images", mock_images)
        monkeypatch.setattr(archive_motion, "_register_navigators", mock_registration)
        monkeypatch.setattr(archive_motion, "correct_imaging", mock_correction)

    def fields(calibration, settings, device):
        assert calibration.kspace is compressed["calibration"]
        refinement = settings.archive.refinement_iterations
        cg = settings.archive.field_map_coil_cg_iterations
        assert (
            has_cal
            and refinement == (0 if scanner == "ge-1mm" else 5)
            and cg == 0
            and str(device) == "cuda:0"
        )
        return (b0, b1), dict(
            field_mapping={"refinement_iterations": refinement},
            calibration_dwell_time_s=settings.dwell_time_s,
        )

    monkeypatch.setattr(pipeline, "field_arrays", fields)

    def recon(data, receive, **params):
        assert cleanup == [False, True]
        assert data is compressed["imaging"] and receive is sens
        assert params["trajectory"].flags.c_contiguous
        np.testing.assert_array_equal(
            params["trajectory"], streams["imaging"].trajectory
        )
        assert params["b0"] is (b0 if has_cal else None)
        assert params["b1"] is (b1 if has_cal else None)
        assert data.shape[0] == 1
        assert params["protocol"].reconstruction_coils == (
            6 if scanner == "siemens-05mm" else 12
        )
        assert params["protocol"].dwell_time_s == scanner_info(scanner)["dwell_time_s"]
        assert "acceleration" not in params
        return SimpleNamespace(
            info={
                "inputs": {},
                "processing": {"b1_source": "supplied"},
                "performance": {"seconds": {}},
            }
        )

    monkeypatch.setattr(pipeline, "reconstruct", recon)
    folder = tmp_path / "intermediates"
    preset = Protocol.load(
        "siemens-075mm-r4" if scanner == "siemens-075mm" else scanner
    )
    params = dict(
        intermediate_dir=folder if save else None,
        protocol=preset.with_settings(
            archive=dict(
                motion=backend,
                navigator_recon=navigator_method,
                navigator_cg_steps=steps,
                motion_interpolation=interpolation or "linear",
            )
        ),
    )
    result = pipeline.reconstruct_archive("private/folder/source", **params)
    assert (
        "source" not in result.info["inputs"]
        and "readout_time_ticks" not in result.info["inputs"]
    )
    processing = result.info["processing"]
    assert processing["shift_mm"] == [1, 2, 3]
    assert processing["retained_coil_energy"] == 0.9
    assert processing["sensitivity_samples"] == 10
    if has_cal:
        assert processing["b1_source"] == "calibration"
        assert processing["calibration_dwell_time_s"] == preset.dwell_time_s
        assert processing["field_mapping"] == {
            "refinement_iterations": preset.archive.refinement_iterations
        }
    else:
        assert "calibration_dwell_time_s" not in processing
        assert "field_mapping" not in processing
    record = processing["motion_correction"]
    if applied:
        assert record["method"] == backend and record["navigator_trs"] == navigator_trs
        np.testing.assert_array_equal(compressed["imaging"], 1j * arrays["imaging"])
        assert record["motion_interpolation"] == (interpolation or "linear")
        if record["motion_interpolation"] == "linear":
            assert record["timing_source"] == (
                "readout_time_ticks"
                if "readout_time_ticks" in meta
                else "uniform_tr_index"
            )
            assert record["imaging_trs"] == 500
        assert record["navigator_recon"] == navigator_method
        assert record.get("navigator_cg_steps") == (
            steps if navigator_method == "cg" else None
        )
        saved = folder / "trajectory.npy"
        np.testing.assert_array_equal(np.load(saved), 0.125)
        assert Protocol.load(folder / "protocol.yaml").archive.motion == backend
    elif backend != "none":
        warning = recwarn.pop(UserWarning)
        assert (
            f"acquired {navigator_trs} navigator TRs per group, need at least 16"
            in str(warning.message)
        )
        assert record == dict(
            method="none",
            requested_method=backend,
            reason="insufficient_navigator_trs",
            navigator_trs=navigator_trs,
        )
    else:
        assert record == {"method": "none"}
    assert not recwarn.list
    if not applied:
        np.testing.assert_array_equal(compressed["imaging"], arrays["imaging"])
        np.testing.assert_array_equal(paired.imaging.trajectory, 0)
        assert (folder / "trajectory.npy").exists() == save
    seconds = result.info["performance"]["seconds"]
    assert {"archive_read", "trajectory_pairing", "receive_maps"} <= seconds.keys()
    assert ("motion_correction" in seconds) == applied
    assert {"navigator_images", "navigator_registration"}.isdisjoint(seconds)
    assert ("field_maps" in seconds) == has_cal
    assert ("save_acquisition" in seconds) == save
    assert ("save_calibration" in seconds) == save
    assert synchronized_devices == [pipeline.torch.device("cuda:0")] * (
        1 + int(has_cal) + int(applied)
    )
    assert folder.exists() == save
    if save:
        saved_protocol = Protocol.load(folder / "protocol.yaml")
        assert saved_protocol.reconstruction_coils == preset.reconstruction_coils
        for role in roles:
            np.testing.assert_array_equal(
                np.load(folder / "acquisition" / f"{role}.npy"), arrays[role]
            )
        assert (folder / "b1.npy").exists() == has_cal
        np.testing.assert_array_equal(
            np.load(folder / "trajectory.npy"), paired.imaging.trajectory
        )
        np.testing.assert_array_equal(
            np.load(folder / "kspace.npy"), compressed["imaging"]
        )
        np.testing.assert_array_equal(np.load(folder / "sens.npy"), sens)
        with pytest.raises(FileExistsError):
            pipeline.reconstruct_archive("source", **params)


@pytest.mark.parametrize(
    "options",
    [
        {"navigator_frequency_hz": float("inf")},
        {"b1_phase_factor": -1},
        {"calibration_dwell_time_s": 0},
        {"compression_tr": "invalid"},
    ],
)
def test_invalid_archive_calibration_options(options):
    with pytest.raises(ValueError):
        Protocol.load("siemens-05mm").with_settings(archive=options)


def test_scanner_protocol_round_trip(tmp_path):

    for scanner, dwell, count in (("siemens-1mm", 5e-6, 5), ("ge-1mm", 4e-6, 0)):
        preset = Protocol.load(scanner)
        assert (
            preset.archive.motion == "afni"
            and preset.archive.motion_interpolation == "linear"
        )
        assert (preset.archive.navigator_recon, preset.archive.navigator_cg_steps) == (
            "rss",
            2,
        )
        assert (
            preset.dwell_time_s == dwell
            and preset.archive.refinement_iterations == count
        )
        override = preset.with_settings(
            archive=dict(
                centering="none",
                motion="simpleitk",
                navigator_recon="cg",
                navigator_cg_steps=5,
                motion_interpolation="group",
                refinement_iterations=2,
                field_map_coil_cg_iterations=1,
            )
        )
        path = tmp_path / "protocol.yaml"
        override.save(path)
        saved = Protocol.load(path)
        assert saved == override and saved.archive.motion_interpolation == "group"
        assert (saved.archive.navigator_recon, saved.archive.navigator_cg_steps) == (
            "cg",
            5,
        )
        assert (
            saved.with_settings(
                archive=dict(navigator_recon="rss")
            ).archive.navigator_recon
            == "rss"
        )
        assert saved.archive.motion == "simpleitk"
        assert saved.with_settings(archive=dict(motion="none")).archive.motion == "none"
        assert (
            override.archive.centering == "none"
            and override.archive.field_map_coil_cg_iterations == 1
        )
    with pytest.raises(ValueError, match="dwell time"):
        pipeline.validate_archive(
            Protocol.load("ge-1mm").with_settings(dwell_time_s=5e-6)
        )


@pytest.mark.parametrize(
    "arguments,expected,nav,steps",
    [
        ([], None, None, None),
        (["--retrospective-sampling"], None, None, None),
        (["--motion", "--navigator-recon", "rss"], "afni", "rss", None),
        (
            [
                "--motion",
                "simpleitk",
                "--navigator-recon",
                "cg",
                "--navigator-cg-steps",
                "3",
                "--motion-interpolation",
                "group",
            ],
            "simpleitk",
            "cg",
            3,
        ),
        (["--motion", "afni"], "afni", None, None),
        (["--motion", "none"], "none", None, None),
    ],
)
def test_archive_recon_cli(tmp_path, monkeypatch, arguments, expected, nav, steps):
    def recon(**kwargs):
        sampling = True if "--retrospective-sampling" in arguments else None
        a = kwargs["protocol"].archive
        assert a.retrospective_sampling is sampling
        assert a.motion == (expected or "afni")
        assert a.motion_interpolation == ("group" if nav == "cg" else "linear")
        assert (a.navigator_recon, a.navigator_cg_steps) == (nav or "rss", steps or 2)
        return SimpleNamespace(
            info={
                "inputs": {},
                "processing": {"b1_source": "supplied"},
                "performance": {"seconds": {}},
            },
            maps=None,
            contrasts={},
            coefficients=pipeline.torch.zeros(1),
        )

    monkeypatch.setattr(pipeline, "reconstruct_archive", recon)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mrf-unroll",
            "archive-recon",
            "scan.dat",
            "--protocol",
            "siemens-1mm",
            *arguments,
            "--out",
            str(tmp_path / "out"),
        ],
    )
    main()


@pytest.mark.parametrize(
    "options",
    [
        {"navigator_recon": "unknown"},
        {"motion_interpolation": "spline"},
        {"navigator_cg_steps": 0},
        {"navigator_cg_steps": -1},
        {"navigator_cg_steps": True},
        {"navigator_cg_steps": 1.5},
    ],
)
def test_invalid_navigator_settings(options):
    with pytest.raises(ValueError, match="[Nn]avigator|motion interpolation"):
        Protocol.load("ge-1mm").with_settings(archive=options)
